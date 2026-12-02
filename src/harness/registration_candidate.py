"""Build a jointly constrained pose candidate and retain the original for review."""
import json,time
from pathlib import Path


def joint_candidate(workspace,original,inputs,previous=None):
    from harness.uncalibrated_workspace import ROOT,PYTHON,BLENDER
    from harness.pose_reuse import retain_source_manifest
    original=Path(original);candidate=original.with_name(original.name+'_joint')
    started=time.monotonic();audit=dict(source=str(original),candidate=str(candidate),GT_used=False,
        quality_accepted=None,selection='Proposed by fixed joint-geometry backend; source-image comparison is mandatory')
    try:
        workspace.run([PYTHON,str(ROOT/'scripts/refine_unknown_pose_graph.py'),'--source',str(original),
            '--output',str(candidate),'--online-candidate'],workspace.root/f'joint_{workspace.versions:02d}.log')
        report=json.loads((candidate/'report.json').read_text())
        if len(report['fused_view_ids'])<2 or report['triangles']<=0:raise ValueError('Joint candidate has no usable multi-view mesh')
    except ValueError as exc:
        audit.update(state='failed',reason=str(exc),elapsed_s=time.monotonic()-started,original_retained=True)
        (original/'joint_candidate_attempt.json').write_text(json.dumps(audit,indent=2));return None
    # Publish both hypotheses before exposing a selection to the agent.
    workspace.run([BLENDER,'--background','--factory-startup','--threads','4','--python',str(ROOT/'scripts/blender_unknown_asset.py'),
        '--','--directory',str(original)],original/'blender.log')
    workspace.run([PYTHON,str(ROOT/'scripts/inspect_unknown_asset.py'),'--asset',str(original)],original/'inspect.log')
    retain_source_manifest(original,inputs,previous)
    audit.update(state='candidate_ready',elapsed_s=time.monotonic()-started,original_retained=True,
        original_fused_views=json.loads((original/'report.json').read_text())['fused_view_ids'],candidate_fused_views=report['fused_view_ids'])
    (candidate/'joint_candidate_attempt.json').write_text(json.dumps(audit,indent=2));return candidate
