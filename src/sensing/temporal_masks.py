"""Causal, bounded frame adapter for the pinned official SAM2 video predictor.

Only the current RGB enters on each call. A grounded image mask initializes
identity; an empty tracked mask remains empty until visual reacquisition.
The upstream inference-state layout is isolated here and checked by replay.
"""
import contextlib
import io
import tempfile
from pathlib import Path
import numpy as np
from PIL import Image


class TemporalMasks:
    def __init__(self,predictor,history=32):
        self.predictor=predictor;self.states={}
        required=max(predictor.num_maskmem*predictor.memory_temporal_stride_for_eval,predictor.max_obj_ptrs_in_encoder)
        if history<required:raise ValueError('Temporal history cannot discard required SAM memory')
        self.history=history

    def normalized(self,rgb):
        import torch
        pixels=np.array(Image.fromarray(rgb).convert('RGB').resize((self.predictor.image_size,)*2))
        tensor=torch.from_numpy(pixels).permute(2,0,1).float()/255.
        mean=torch.tensor([.485,.456,.406])[:,None,None];std=torch.tensor([.229,.224,.225])[:,None,None]
        return (tensor-mean)/std

    def seed(self,camera,step,rgb,mask):
        if mask.shape!=rgb.shape[:2]:raise ValueError('Seed mask/image shape mismatch')
        if mask.sum()<40 or mask.mean()>.65:
            self.states.pop(camera,None);return False
        # Upstream initializes from a folder. Replace its one bootstrap JPEG
        # tensor and cached feature immediately with the exact lossless RGB.
        with tempfile.TemporaryDirectory(prefix='ara-sam-seed-') as tmp,contextlib.redirect_stderr(io.StringIO()):
            Image.fromarray(rgb).save(Path(tmp)/'000000.jpg',quality=100,subsampling=0)
            state=self.predictor.init_state(video_path=tmp,offload_video_to_cpu=True,offload_state_to_cpu=False)
        state['images']={0:self.normalized(rgb)};state['cached_features'].clear()
        self.predictor.add_new_mask(state,frame_idx=0,obj_id=1,mask=mask)
        with contextlib.redirect_stderr(io.StringIO()):
            list(self.predictor.propagate_in_video(state,start_frame_idx=0,max_frame_num_to_track=0))
        self.states[camera]={'state':state,'index':0,'step':int(step),'seed_step':int(step),'mask':mask.copy()}
        return True

    def track(self,camera,step,rgb):
        stream=self.states.get(camera)
        if stream is None:return None
        if step<stream['step']:raise ValueError('Temporal masks require chronological RGB')
        state=stream['state']
        if rgb.shape[:2]!=(state['video_height'],state['video_width']):raise ValueError('Camera dimensions changed during tracking')
        if step==stream['step']:return stream['mask'].copy(),stream.get('score',1.)
        index=stream['index']+1;state['images'][index]=self.normalized(rgb);state['num_frames']=index+1
        with contextlib.redirect_stderr(io.StringIO()):
            result=list(self.predictor.propagate_in_video(state,start_frame_idx=index,max_frame_num_to_track=0))
        if len(result)!=1 or result[0][0]!=index:raise RuntimeError('SAM2 returned an unexpected frame')
        mask=(result[0][2][0,0]>0).cpu().numpy()
        outputs=state['output_dict_per_obj'][0]
        current=outputs['non_cond_frame_outputs'][index]
        score=float(current['object_score_logits'].sigmoid().item())
        for key in list(outputs['non_cond_frame_outputs']):
            if key<index-self.history:del outputs['non_cond_frame_outputs'][key]
        for key in list(state['frames_tracked_per_obj'][0]):
            if key and key<index-self.history:del state['frames_tracked_per_obj'][0][key]
        state['images']={index:state['images'][index]}
        stream.update(index=index,step=int(step),mask=mask,score=score)
        return mask.copy(),score

    def audit(self,camera):
        stream=self.states.get(camera)
        if stream is None:return {'available':False}
        return {'available':True,'seed_step':stream['seed_step'],'last_step':stream['step'],
            'frames_processed':stream['index']+1,'retained_RGB_frames':len(stream['state']['images']),
            'retained_temporal_outputs':len(stream['state']['output_dict_per_obj'][0]['non_cond_frame_outputs']),
            'history_limit':self.history,'scope':'Causal predicted target mask memory; neither segmentation truth nor pose validation.'}
