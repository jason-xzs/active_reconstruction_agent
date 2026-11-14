"""Preserve evidence restrictions when editing a generated checkpoint."""


def inherited_generation_provenance(source):
    keys=('GT_pose_used_for_generation','GT_geometry_used_for_generation',
          'known_fixture_pose_used','source_evaluation_informed',
          'proposal_used_prior_evaluation_diagnosis','manual_RGB_prompts_used','manual_RGB_source_anchors_used',
          'manual_region_annotation_inherited','additional_static_diagnostic_views',
          'known_static_workspace_calibration','publication_eligible')
    result={key:source[key] for key in keys if key in source}
    informed=bool(source.get('source_evaluation_informed') or
                  source.get('proposal_used_prior_evaluation_diagnosis'))
    privileged=bool(source.get('GT_used_for_generation') or
                    source.get('GT_pose_used_for_generation') or
                    source.get('known_fixture_pose_used') or
                    source.get('GT_geometry_used_for_generation'))
    result['GT_used_for_generation']=privileged
    if informed:result['source_evaluation_informed']=True
    if privileged or informed or source.get('manual_RGB_prompts_used') or source.get('manual_RGB_source_anchors_used') or source.get('manual_region_annotation_inherited'):result['publication_eligible']=False
    return result
