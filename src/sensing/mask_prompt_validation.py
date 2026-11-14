"""Select SAM predictions that honor explicit RGB-grounded pixel anchors."""
import numpy as np


def select_mask(masks,scores,points=None,labels=None):
    masks=np.asarray(masks,dtype=bool);h,w=masks.shape[1:]
    areas=masks.reshape(len(masks),-1).sum(1);valid=(areas>24)&(areas<h*w*.7)
    if points is not None:
        xy=np.rint(points).astype(int);xy[:,0]=np.clip(xy[:,0],0,w-1);xy[:,1]=np.clip(xy[:,1],0,h-1)
        valid&=np.all(masks[:,xy[:,1],xy[:,0]]==np.asarray(labels)[None,:],axis=1)
    return int(np.argmax(np.where(valid,scores,-np.inf))) if valid.any() else None
