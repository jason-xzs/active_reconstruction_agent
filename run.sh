#!/usr/bin/env bash
set +x  # Never trace credential handling, even when invoked with bash -x.
set -euo pipefail
umask 077

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Current experiments use the frozen release explicitly. Historical defaults
# must not silently select API authentication, a different model or a mesh route.
if [[ "${1:-}" == --legacy ]]; then
  shift
else
  case "${1:-}" in
    --validated-program|--check-real|--status|--logs|--stop|--help|-h|"") ;;
    *)
      printf '%s\n' '请显式选择当前入口：./run.sh --validated-program --inputs <原始输入.json> --output <新目录>。' >&2
      printf '%s\n' '旧命令需在最前面加 --legacy；不会自动切换账号、模型或重建路线。' >&2
      exit 2
      ;;
  esac
fi
case "${1:-}" in
  --validated-program)
    shift
    exec python3 "$ROOT_DIR/scripts/run_validated_program.py" "$@"
    ;;
  --check-real)
    exec python3 "$ROOT_DIR/scripts/validate_real_config.py" --config "${2:?provide a real robot config JSON}"
    ;;
  --status|--logs|--stop|--key|--retry)
    operation="${1#--}"
    shift
    exec python3 "$ROOT_DIR/scripts/background_job.py" "$operation" "$@"
    ;;
  --help|-h|"")
    cat <<'USAGE'
当前重建入口：./run.sh --validated-program --release <本地版本记录.json> --inputs <原始输入.json> --output <新输出目录>
  --check-only      只检查固定版本与输入，不调用模型
版本记录由 --release 或 PAMI_PROGRAM_RELEASE 指定，也可放在本地 configs/active_program_release.json。
GitHub 仅同步代码；版本记录、实验结果和论文保留在研究工作区。
Agent 从原始 RGB-D 测量并编写 Blender 程序，不提供初始 TSDF 网格。
仿真实验按已登记的 cohort 脚本执行；先查 docs/CURRENT_WORK.md 与实际进程，避免重复启动。
  --status [名称]  查看状态（默认最近任务；不需要 key）
  --logs [名称]    跟踪日志（Ctrl+C 只退出查看，不停止任务）
  --stop [名称]    停止任务
  --check-real <配置.json>  离线检查真机配置，不加载 SDK、不连接或移动设备
历史命令：./run.sh --legacy <旧参数>，仅用于明确复现旧流程。
当前研究结果以完整对象组的实际评测为准，入口通过检查不等于质量达标。
USAGE
    exit 0
    ;;
esac
wait_key=false
replace=false
run_name=""
object_name="cube"
reconstruct_source=""
reconstruction_backend="viga"
selected_model=""
selected_effort=""
selected_geometry=""
sim_args=()
while (($#)); do
  case "$1" in
    --wait-key) wait_key=true; shift ;;
    --name) run_name="${2:?--name needs a value}"; shift 2 ;;
    --replace) replace=true; shift ;;
    --reconstruct) reconstruct_source="${2:?--reconstruct needs a source}"; shift 2 ;;
    --procedura) reconstruct_source="${2:?--procedura needs a source}"; reconstruction_backend="procedura"; shift 2 ;;
    --model) selected_model="${2:?--model needs a value}"; shift 2 ;;
    --reasoning-effort) selected_effort="${2:?--reasoning-effort needs a value}"; shift 2 ;;
    --geometry-backend) selected_geometry="${2:?--geometry-backend needs a value}"; shift 2 ;;
    --object) object_name="${2:?--object needs a value}"; sim_args+=("$1" "$2"); shift 2 ;;
    *) sim_args+=("$1"); shift ;;
  esac
done
run_name="${run_name:-$object_name}"
if [[ -n "$reconstruct_source" ]]; then
  if [[ ! -d "$reconstruct_source" ]]; then
    reconstruct_source="$(python3 "$ROOT_DIR/scripts/artifacts.py" locate "$reconstruct_source")"
  fi
  reconstruct_source="$(cd "$reconstruct_source" && pwd)"
  [[ "$run_name" != "$object_name" ]] || run_name="${object_name}_${reconstruction_backend}"
fi
set -- "${sim_args[@]}"
export TERM=xterm
export OMNI_KIT_ACCEPT_EULA=YES
if [[ -f /share/personal/xiangzishang/omnisugar/env.sh ]]; then source /share/personal/xiangzishang/omnisugar/env.sh; fi
if [[ -f "$ROOT_DIR/configs/runtime.env" ]]; then source "$ROOT_DIR/configs/runtime.env"; fi
export ISAAC_PYTHON="${ISAAC_PYTHON:-/share/personal/xiangzishang/omnisugar/envs/isaac/bin/python}"
export VIGA_PYTHON="${VIGA_PYTHON:-/share/personal/xiangzishang/omnisugar/envs/viga/bin/python}"
export CONDA_PREFIX="$(dirname "$(dirname "$ISAAC_PYTHON")")"
export PATH="$CONDA_PREFIX/bin:$PATH"
export ISAACLAB_ROOT="${ISAACLAB_ROOT:-/share/personal/xiangzishang/omnisugar/software/IsaacLab-v2.3.0}"
export GPT6_ASTRA_BASE_URL="${GPT6_ASTRA_BASE_URL:-https://ai2robcowork.site/openai/v1}"
export AGENT_MODEL="${selected_model:-${AGENT_MODEL:-${GPT6_ASTRA_MODEL:-gpt-6-astra}}}"
export AGENT_REASONING_EFFORT="${selected_effort:-${AGENT_REASONING_EFFORT:-${GPT6_ASTRA_REASONING_EFFORT:-high}}}"
export RECONSTRUCTION_GEOMETRY="${selected_geometry:-${RECONSTRUCTION_GEOMETRY:-code}}"
case "$RECONSTRUCTION_GEOMETRY" in code|rgb-mvs|rgb-code|rgbd-mesh) ;; *) echo 'Unknown geometry backend' >&2; exit 2 ;; esac
export GPT6_ASTRA_TIMEOUT="${GPT6_ASTRA_TIMEOUT:-600}"
# Retry transient service failures until recovery or an explicit --stop. This
# does not retry authentication failures, invalid robot actions or unsafe paths.
export AGENT_SERVICE_RETRY_ATTEMPTS="${AGENT_SERVICE_RETRY_ATTEMPTS:-0}"
export PYTHONUNBUFFERED=1
printf '模型：%s；推理强度：%s\n' "$AGENT_MODEL" "$AGENT_REASONING_EFFORT"

use_api=true
for arg in "$@"; do
  [[ "$arg" != --no-api ]] || use_api=false
done
if [[ -n "$reconstruct_source" ]] && ! "$use_api"; then
  echo 'VIGA 重建需要真实 API；本地接线检查请运行 scripts/check_viga.py。' >&2
  exit 2
fi
export ASTRA_AUTH_FILE="${ASTRA_AUTH_FILE:-/root/.codex/auth.json}"
if "$use_api" && ! "$wait_key" && [[ ! -r "$ASTRA_AUTH_FILE" ]]; then
  if [[ -z "${GPT6_ASTRA_API_KEY:-}" ]]; then
    if ! { read -rsp 'AI2RobCoWork API key: ' GPT6_ASTRA_API_KEY </dev/tty; } 2>/dev/tty; then
      printf '\n请在交互终端运行此脚本并输入 key。\n' >&2
      exit 2
    fi
    printf '\n' >/dev/tty
  fi
  if [[ -z "$GPT6_ASTRA_API_KEY" ]]; then
    echo "GPT6_ASTRA_API_KEY is empty" >&2
    exit 2
  fi
  export GPT6_ASTRA_API_KEY
fi

job_options=(--name "$run_name")
if "$replace"; then job_options+=(--replace); fi
if "$wait_key" && "$use_api"; then
  job_options+=(--wait-key)
fi
if [[ -n "$reconstruct_source" ]]; then
  [[ -x "$VIGA_PYTHON" ]] || { echo "Missing VIGA environment: $VIGA_PYTHON" >&2; exit 2; }
  reconstruction_script="$ROOT_DIR/scripts/viga_reconstruct.py"
  if [[ "$reconstruction_backend" == procedura ]]; then reconstruction_script="$ROOT_DIR/scripts/procedura_reconstruct.py"; fi
  "$VIGA_PYTHON" "$ROOT_DIR/scripts/background_job.py" start "${job_options[@]}" -- \
    "$VIGA_PYTHON" "$ROOT_DIR/scripts/preflight_runner.py" '{job_dir}' -- \
    "$VIGA_PYTHON" "$reconstruction_script" \
    --source "$reconstruct_source" --output-dir '{job_results}' "$@"
else
  "$ISAAC_PYTHON" "$ROOT_DIR/scripts/background_job.py" start "${job_options[@]}" -- \
    "$ISAAC_PYTHON" "$ROOT_DIR/scripts/preflight_runner.py" '{job_dir}' -- \
    "$ISAACLAB_ROOT/isaaclab.sh" -p "$ROOT_DIR/src/simulation.py" \
    --headless --enable_cameras --output-dir '{job_results}' "$@"
fi
unset GPT6_ASTRA_API_KEY
printf '已返回终端，可安全关闭。查看状态：./run.sh --status\n'
printf '查看日志：./run.sh --logs（Ctrl+C 只退出查看）\n'
