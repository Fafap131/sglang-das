#!/usr/bin/env bash

set -euo pipefail
ulimit -c 0

# DeepSeek V4.1 W4A8 decode DP8：单节点 8 卡。

# Launch the owner in one terminal. Restart only clients in a second terminal.
role=${1:-help}
case "$role" in
    daemon|client|check|baseline) shift ;;
    *) echo "bash d_cache.sh {check|daemon|client|baseline} [s4] [PORT]"; exit 2 ;;
esac
positional_args=()
model_path_override=""
weight_loader_args=()
node_arg=""

usage() {
    echo "用法: $0 [s1|s2|s3|s4|s7] [PORT] [MODEL_PATH]"
    echo "      默认 s4 / 30001 / /data_docker/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/"
}
fail() { echo "ERROR: $*" >&2; exit 1; }
is_node() {
    case "$1" in
        s1|s2|s3|s4|s7|1|2|3|4|7) return 0 ;;
        *) return 1 ;;
    esac
}
while (($#)); do
    case "$1" in
        -h|--help) usage; exit 0 ;;
        --prefetch-checkpoints) weight_loader_args=(--weight-loader-prefetch-checkpoints); shift ;;
        --model-path)
            (($# >= 2)) || fail "$1 缺少值"
            [[ -n "$2" && "$2" != -* ]] || fail "$1 缺少值"
            model_path_override=$2
            shift 2 ;;
        -*) fail "未知参数: $1；请使用 --help" ;;
        *)
            if [[ -z "$node_arg" && ${#positional_args[@]} -eq 0 ]] && is_node "$1"; then
                node_arg=$1
                shift
            else
                positional_args+=("$1")
                shift
            fi
            ;;
    esac
done
((${#positional_args[@]} <= 2)) || fail '最多接受 PORT 和 MODEL_PATH 两个位置参数'

NODE="${node_arg:-${DECODE_NODE:-s4}}"
NODE="$(echo "${NODE}" | tr '[:upper:]' '[:lower:]')"
case "${NODE}" in
    s1|1)
        HOST=10.41.103.12
        SOCKET_IFNAME=enp10s0f4u2c2
        NODE=s1
        ;;
    s2|2)
        HOST=10.41.103.10
        SOCKET_IFNAME=enp10s0f4u2
        NODE=s2
        ;;
    s3|3)
        HOST=10.41.101.164
        SOCKET_IFNAME=eth0
        NODE=s3
        ;;
    s4|4)
        HOST=10.41.103.4
        SOCKET_IFNAME=enp10s0f4u2
        NODE=s4
        ;;
    s7|7)
        HOST=10.41.103.8
        SOCKET_IFNAME=enp10s0f4u2
        NODE=s7
        ;;
    *)
        echo "Usage: $0 [s1|s2|s3|s4|s7] [PORT] [MODEL_PATH]   # s4=default 10.41.103.4" >&2
        exit 1
        ;;
esac




export PYTHONPATH=/workspace/supernode/code/sglang-das/python:${PYTHONPATH:-}
export SGLANG_HCU_MEGA_MOE_RUNTIME=deep_gemm
export SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK=512
export MEGAMOE_W4A8_DECODE_OPT_ENABLE=1

readonly PORT="${positional_args[0]:-30001}"
readonly MODEL_PATH="${model_path_override:-${positional_args[1]:-/data_docker/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8/}}"
readonly CPU_OFFLOAD_GB="${CPU_OFFLOAD_GB:-0}"
readonly DIST_TIMEOUT="${DIST_TIMEOUT:-1800}"
readonly BOOTSTRAP_PORT="${BOOTSTRAP_PORT:-8998}"

[[ -r "$MODEL_PATH/config.json" ]] || fail "无法读取模型配置：$MODEL_PATH/config.json"
command -v sglang >/dev/null || fail '未找到 sglang，请在 decode 容器内执行'

# GEMM / LightOp，与 p.sh 一致
export GEMM_PACKAGE_ROOT=/opt/dtk/gemm_tuned_1205/v1-roc-rollback20/
export GEMM_TUNING_ROOT="${GEMM_TUNING_ROOT:-$GEMM_PACKAGE_ROOT}"
export SGLANG_USE_W4A8_CONTIGUOUS_HIPC=1
export SGLANG_DSV41_INT8_SERVICE_OPT=1
export LIGHTOP_GEMM_W8A8_SMOOTH=1
export SGLANG_USE_LIGHTOP=1
unset ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH
export ROCBLAS_TENSILE_LIBPATH=$GEMM_TUNING_ROOT/rocblas/library_gpu6
export HIPBLASLT_TENSILE_LIBPATH=$GEMM_TUNING_ROOT/hipblaslt/library
export HIPBLASLT_TUNING_OVERRIDE_FILE=$GEMM_TUNING_ROOT/hipblaslt.config
export SGLANG_DSV41_INT8_SERVICE_ALGO_CONFIG=$GEMM_TUNING_ROOT/service-int8.json
export SGLANG_DSV41_INT8_BLASLT_ALGO_CONFIG=$GEMM_TUNING_ROOT/wo-a.json



export SGLANG_OPT_SWIGLU_CLAMP_FUSION=false
export SGLANG_USE_AITER=0
export SGLANG_USE_AITER_AG=0
export SGLANG_ROCM_USE_AITER_MOE=0
export SGLANG_USE_LIGHTOP_GROUP_FP8_QUANT=1
export SGLANG_USE_DPSKV4_LIGHTOP_QUANT_K_CACHE=1
export SGLANG_USE_DPSKV4_LIGHTOP_RMSNORM=1
export SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1
export SGLANG_HCU_DSV41_ENGRAM_HOST_TABLE_LAYOUT=per_rank
export SGLANG_HCU_ENABLE_DSV41_W4A8_ENGRAM_LOAD_OPTIMIZATION=1
export SGLANG_DSV4_SPLIT_PREFILL_DECODE_MLA=1
export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL=1
export SGLANG_KVALLOC_KERNEL=0
export HSA_USERPTR_FOR_PAGED_MEM=0
export SGLANG_HCU_DSV41_BF16_MAIN_PROJ_PREPACK=1

readonly RDMA_DEVICES=mlx5_0,mlx5_1,mlx5_2,mlx5_3,mlx5_4,mlx5_5,mlx5_6,mlx5_7
export SGLANG_HOST_IP="$HOST"
export NCCL_SOCKET_IFNAME="$SOCKET_IFNAME"
export GLOO_SOCKET_IFNAME="$SOCKET_IFNAME"
export UCX_NET_DEVICES="$RDMA_DEVICES"
export MC_ALLOWED_IBV_DEVICES="$RDMA_DEVICES"
export ROCSHMEM_MAX_NUM_CONTEXTS=48
export MC_ENABLE_DEST_DEVICE_AFFINITY=1
export SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT=1200
export SGLANG_DISAGGREGATION_WAITING_TIMEOUT=1200
export SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER=1

export NCCL_IB_HCA="$RDMA_DEVICES"
export NCCL_IB_DISABLE=0
export HIP_GRAPH_ACCUMULATE_DISPATCH=1
export HIP_GRAPH_USE_CMD_CACHE=0
export ROCSHMEM_IB_GID_INDEX=0
export MC_GID_INDEX=0

export SGLANG_OPT_DSV41_SMALL_OP_FUSION=1

# decode DP8 专用，p.sh 的 prefill/CP 开关不带到这里
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=256
export SGLANG_HCU_OPT_ENGRAM_GATE=1
export SGLANG_USE_W4A8_MASKED_HIPC=1
export SGLANG_HCU_FUSED_MHC_BOUNDARY=1
export SGLANG_HEALTH_CHECK_TIMEOUT=10000
export HIP_BUFFER_EXTRA_SIZE=0
export DEEPEP_CPU_TIMEOUT_SECS=300
export W8A8_SUPPORT_METHODS=3
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=lightop
#export SGLANG_SIMULATE_ACC_LEN=3.7
#export SGLANG_SIMULATE_ACC_METHOD=match-expected
export SGLANG_HCU_DSV41_W4A8_HIPC_TUNING=1

[[ "$NODE" == s4 && "$CPU_OFFLOAD_GB" == 0 ]] || fail 'Requires S4 and CPU_OFFLOAD_GB=0'
[[ -r /workspace/tencent-sn/recheck/wo/D_static64.json ]] || fail 'Missing static expert map'
[[ "$(realpath "$MODEL_PATH")" == /data_docker/model/DeepSeek-V4.1-Flash-1017-Channel-INT4-w4a8 ]] || fail 'Requires DSV4.1 Flash Channel INT4 W4A8'
export SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE="/tmp/s4_w4a8_{device_uuid}.sock"
export SGLANG_WEIGHT_CACHE_READY_TEMPLATE="/tmp/s4_w4a8_{device_uuid}.ready"
export SGLANG_HCU_DSV41_W4A8_IPC=1
case "$role" in
    daemon) command_args=(python -m sglang.srt.weight_cache.daemon) ;;
    client) command_args=(sglang serve --weight-cache-mode client) ;;
    baseline) unset SGLANG_HCU_DSV41_W4A8_IPC; command_args=(sglang serve) ;;
    check) command_args=(python -B "$(dirname "$0")/check_d_cache.py") ;;
esac

LOG_STAMP="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/logs/${LOG_STAMP%%_*}"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/cache_${role}_${LOG_STAMP}.log"
printf '[INFO] W4A8 DP8 decode node=%s host=%s if=%s port=%s\n' \
    "$NODE" "$HOST" "$SOCKET_IFNAME" "$PORT" | tee -a "$LOG_FILE"

"${command_args[@]}" \
    --model-path "$MODEL_PATH" \
    --tp-size 8 \
    --dp 8 \
    --ep 8 \
    --enable-dp-attention \
    --enable-dp-lm-head \
    --reasoning-parser auto \
    --tool-call-parser auto \
    --host "$HOST" \
    --port "$PORT" \
    --trust-remote-code \
    --disable-radix-cache \
    --mem-fraction-static "${MEM_FRACTION_STATIC:-0.85}" \
    --cpu-offload-gb "$CPU_OFFLOAD_GB" \
    --dist-timeout "$DIST_TIMEOUT" \
    --moe-runner-backend deep_gemm \
    --moe-a2a-backend deepep \
    --disable-custom-all-reduce \
    --cuda-graph-max-bs-decode 32 \
    --speculative-algorithm DSPARK \
    --speculative-dspark-block-size 5 \
    --speculative-moe-a2a-backend deepep \
    --speculative-moe-runner-backend deep_gemm \
    --disaggregation-ib-device "$RDMA_DEVICES" \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --ep-num-redundant-experts 64 \
    --ep-dispatch-algorithm static \
    --init-expert-location /workspace/tencent-sn/recheck/wo/D_static64.json \
    --tokenizer-worker-num 4 \
    --max-running-requests 512 \
    "${weight_loader_args[@]}" \
    2>&1 | tee -a "$LOG_FILE"
