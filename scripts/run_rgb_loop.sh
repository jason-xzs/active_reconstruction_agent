#!/usr/bin/env bash
# Agent-authored Blender code is the primary route; measurement backends are explicit comparisons.
set +x
set -euo pipefail
rgb_loop_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "${1:-}" in
  --help|-h|--status|--logs|--stop|--key|--retry|--check-real)
    exec "$rgb_loop_root/run.sh" "$@" ;;
esac
for rgb_loop_arg in "$@"; do
  case "$rgb_loop_arg" in
    --reconstruct|--procedura)
      printf 'This entry starts new RGB episodes; use run.sh for frozen reconstruction comparisons.\n' >&2
      exit 2 ;;
  esac
done
export VIGA_RESPONSE_STREAM="${VIGA_RESPONSE_STREAM:-1}"
export VIGA_VIEW_SIZE="${VIGA_VIEW_SIZE:-512}"
export ONLINE_MODEL_GENERATOR_ROUNDS="${ONLINE_MODEL_GENERATOR_ROUNDS:-4}"
export RGB_MVS_SURFACE="${RGB_MVS_SURFACE:-adaptive_poisson}"
export RGB_MVS_TEXTURE="${RGB_MVS_TEXTURE:-adaptive_clean}"
export SAM_TEMPORAL_MASKS="${SAM_TEMPORAL_MASKS:-1}"
# SAM internally resizes its input. Tiny tabletop targets lose their holes and
# corners in a whole-frame resize; segment a padded RGB-grounded target crop.
export SAM_TARGET_CROP="${SAM_TARGET_CROP:-1}"
# Later explicit CLI arguments override these defaults in the underlying parser.
exec "$rgb_loop_root/run.sh" --geometry-backend code --sensor-mode rgb \
  --task full --reconstruction-mode online --camera-width 1280 --camera-height 960 \
  --explore-views 7 --view-hold-steps 36 --max-view-steps 3200 \
  --max-joint-step 0.003 --video-step 8 "$@"
