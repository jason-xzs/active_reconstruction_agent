#!/usr/bin/env bash
set -euo pipefail
software="${PROCEDURA_SOFTWARE_ROOT:-/share/personal/xiangzishang/omnisugar/software}"
# Resolve only this compiler's dependencies; do not change the Python/Isaac environment.
export LD_LIBRARY_PATH="$software/procedura/runtime/usr/lib/x86_64-linux-gnu:$software/procedura/openscad.extracted/usr/lib:$software/../envs/isaac/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_QPA_PLATFORM=offscreen
exec "$software/procedura/openscad.extracted/AppRun" "$@"
