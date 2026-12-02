# Project requirements

## GitHub publication scope

The user explicitly requires source-only updates, matching the previous code export. Include source code, scripts, prompts, configuration templates and necessary usage documentation. Do not upload manuscripts, PDFs, LaTeX, result tables, figures, scores, cost ledgers, experiment reports, frozen experiment bundles, logs, datasets, model weights or project test suites. Keep those materials in the research workspace. A request to update GitHub does not authorize publishing research documents or results.

- Paper files are user-controlled. Do not rewrite manuscript prose, methods,
  figures or structure while progressing experiments. The 2026-11-17 request
  authorizes reverting this conversation's paper edits and filling only the
  existing reconstruction result table. Later edits require an explicit request.
- Inspect recorded account usage before expanding model experiments. Prefer
  replaying existing evidence for debugging; do not launch redundant whole runs
  or change the selected model merely to save quota. No new quota cap is implied.

Read `configs/research_contract.json` before changing or running the main method.
It records explicit user requirements, not an experimental recommendation.

- The user does not calibrate the three cameras' extrinsics or hand-eye transforms.
  RGB and depth may be used. Relative camera/object poses may be estimated from
  observations, with recorded provenance. Simulator camera poses must not enter
  online control/reconstruction as known extrinsics.
- Codex CLI with the current saved ChatGPT account login controls the task
  (user switched from exhausted API credit on 2026-11-17). API-key mode remains
  an explicit historical option, not an automatic fallback. Grasp inputs are
  top + left wrist; reconstruction inputs are top + right wrist. Do not restore
  a measured-target grasp macro or fixed grasp as an invisible fallback.
- Keep motion execution guards separate from visual held judgments and from
  geometric registration needed to fuse observations. A registration failure
  is not itself proof of a failed grasp.
- Current unknown-extrinsic control is under `src/runtime/rgb_episode.py`.
  `uncalibrated` permits agent-selected camera-Z depth queries; `rgb-proprio`
  is its strict RGB ablation. No world target location is supplied in either.
  `legacy-geometry` is historical reproduction only. Do not present its results
  as mainline evidence. Preserve failures and unknown API usage.
- No grasp success-rate paper metric. No verified C2/memory-benefit or SOTA
  claims without experiments. Real hardware remains deferred.
- Stop unproductive same-evidence iterations. Provide MP4/images, not HTML.
- Raw photos, accepted assets, source manifests, budgets and failures are
  evidence. Archive with the path map before removing historical directories;
  delete only identified regenerable caches/duplicates.
- Adding a tool is not completing a workflow. Verify the default entry point,
  model-facing input, underlying executor dependencies and saved outputs.
