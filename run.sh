#!/usr/bin/env bash
set +x  # Never trace credential handling, even when invoked with bash -x.
set -euo pipefail
umask 077

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
  --check-real)
    exec python3 "$ROOT_DIR/scripts/validate_real_config.py" --config "${2:?provide a real robot config JSON}"
    ;;
  --status|--logs|--stop|--key|--retry)
    operation="${1#--}"
    shift
    exec python3 "$ROOT_DIR/scripts/background_job.py" "$operation" "$@"
    ;;
  --help|-h)
    cat <<'USAGE'
用法：./run.sh --name cube [--replace] [仿真参数，如 --object cube]
从运行配置或 ASTRA_AUTH_FILE 指定的本地凭据读取 key 并提交后台；也支持终端隐藏输入。
复用已验证的 RGB 测量/编辑配置：./scripts/run_rgb_loop.sh --name <名称> --object teddy [仿真参数]
  --status [名称]  查看状态（默认最近任务；不需要 key）
  --logs [名称]    跟踪日志（Ctrl+C 只退出查看，不停止任务）
  --stop [名称]    停止任务
  --name <名称>      输出目录名称，如 cube、doll；不生成时间戳
  --replace          明确替换同名已结束结果；运行中的任务不可覆盖
  --reconstruct <名称或路径>  用 VIGA + 所选模型 + Blender 重建已有观测，输出另起名称
  --procedura <名称或路径>   用官方 Procedura 对已有 RGB 观测做独立建模对照
  --model <模型ID>    抓取、视觉定位和建模统一使用此模型；默认 gpt-6-astra
  --reasoning-effort <强度>  默认 high
  --geometry-backend code|rgb-mvs|rgb-code|rgbd-mesh  代码 / RGB网格 / RGB约束代码 / 实测深度网格
  --asset <asset.json>  使用注册的新资产（替代 --object）
  --sensor-mode rgb|top_rgbd|rgbd  纯RGB / 顶部深度 / 三相机RGB-D；均不使用物体真值
  --task grasp       只抓取和验证抬升；默认 full 继续观察/重建
  --check-real <配置.json>  离线检查真机配置，不加载 SDK、不连接或移动设备
  --wait-key         先创建后台任务，等待用户用 --key 输入密钥
  --key [名称]     仅向等待中的任务隐藏输入 key；不启动第二份任务
  --retry [名称]   修复接口后重试启动检查；沿用后台内存 key
结果与日志保存在 outputs/<名称>/。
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
