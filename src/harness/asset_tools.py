"""Document executable edit capabilities, not object-specific repair advice."""


def texture_edit_feedback(asset):
    """Expose what a local edit actually changed, including measured vetoes."""
    import json
    from pathlib import Path
    path=Path(asset)/'observed_texture_refresh.json'
    if not path.exists():return None
    report=json.loads(path.read_text());patches=[]
    for patch in report.get('texture_report',{}).get('patches',[]):
        support=patch.get('support_diagnostics',{})
        patches.append({'observation_index':patch['observation_index'],
            'selected_faces':patch['selected_faces'],
            'local_mask_repair':patch.get('local_mask_repair'),
            'support_rejection_counts':support.get('disjoint_face_counts',{}),
            'self_visibility_rejected':support.get('self_visibility_rejected'),
            'robot_visibility_rejected':support.get('robot_visibility_rejected')})
    return {'selection':report.get('selection'),'geometry_unchanged':report.get('geometry_unchanged'),
            'measured_mask_support':report.get('texture_report',{}).get('measured_mask_support'),
            'patches':patches,'scope':'Execution support counts, not quality acceptance. A supported edit can affect only a small fraction of the requested region; inspect its visible result.'}

EDIT_INTERFACE={
    'code_format':'Top-level Blender Python. Existing meshes are loaded; bpy is available. Do not recreate, load or export the scene.',
    'stage':'appearance preserves all geometry; grouping preserves the combined surface; geometry requires an actual surface change.',
    'appearance_helper':"refresh_observed_texture(object_names, selection='coherent', source_patches=None, atlas_texel_m=None, seam_leveling=False)",
    'selection':{
        'coherent':'Adjacent-face source consistency with existing source priorities.',
        'projected_resolution':'Choose best resolved frontal source per texel, retaining masks, depth, visibility and robot exclusions; no manual regions.',
        'depth_coherent':'Remove hard pregrasp-photo priority; retain registered RGB-D or a valid initial measured anchor.',
        'native_photo_patch':'Copy supported original photo pixels into unused existing atlas storage and update UVs; existing geometry and other used pixels stay unchanged. Requires explicit source_patches; no new markings.',
    },
    'source_patches':{'format':[{'observation_index':'integer from inspect_view, NOT view_id',
                                'roi_xyxy_1000':'[left,top,right,bottom] in full-image normalized coordinates'}],
                      'limits':'1..4 rectangles, measured depth and visibility required. Foreground omissions may be restored only when connected to original foreground and supported by measured depth plus the first generated surface. Allowed with coherent or native_photo_patch; seam_leveling=False. Choose regions from inspect_view yourself; no evaluator crops or GT.'},
    'seam_leveling':'Allowed only with coherent, global_coherent or depth_coherent, and without source_patches. projected_resolution requires seam_leveling=False.',
    'constraints':'Use current scene object names. No reference geometry or new image generation. Inspect after any edit; a successful export does not certify appearance.',
}
