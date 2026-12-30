#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VLLM="${VLLM:-vllm}"

MODEL_Q35_9B="${MODEL_Q35_9B:-Qwen/Qwen3.5-9B}"
MODEL_Q3_14B="${MODEL_Q3_14B:-Qwen/Qwen3-14B}"
MODEL_Q25_32B="${MODEL_Q25_32B:-Qwen/Qwen2.5-32B-Instruct}"

mkdir -p "$ROOT/logs" "$ROOT/runs" "$ROOT/report"

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES:-0,1,2}"
GPU0="${GPUS[0]}"
GPU1="${GPUS[1]:-${GPUS[0]}}"
GPU2="${GPUS[2]:-${GPUS[0]}}"

export VLLM_USE_FLASHINFER_SAMPLER="${VLLM_USE_FLASHINFER_SAMPLER:-0}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}"

VLLM_PIDS=()
stop_vllm() {
  for pid in "${VLLM_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  wait "${VLLM_PIDS[@]}" 2>/dev/null || true
  VLLM_PIDS=()
}
trap stop_vllm EXIT INT TERM

start_pair() {
  local mpath="$1" mname="$2" p1="$3" p2="$4" mlen="$5" util="$6" seqs="$7"
  shift 7
  for pair in "${GPU0}:${p1}" "${GPU1}:${p2}"; do
    local g="${pair%%:*}" p="${pair##*:}"
    CUDA_VISIBLE_DEVICES="$g" "$VLLM" serve "$mpath" \
      --served-model-name "$mname" --dtype bfloat16 --max-model-len "$mlen" \
      --gpu-memory-utilization "$util" --max-num-seqs "$seqs" \
      --generation-config vllm --disable-uvicorn-access-log \
      --host 127.0.0.1 --port "$p" "$@" > "$ROOT/logs/vllm_${mname}_${p}.log" 2>&1 &
    VLLM_PIDS+=("$!")
  done
  for p in "$p1" "$p2"; do
    for i in $(seq 1 240); do
      curl -sf "http://127.0.0.1:${p}/health" > /dev/null && break
      if [ "$i" -eq 240 ]; then tail -n 40 "$ROOT/logs/vllm_${mname}_${p}.log"; exit 1; fi
      sleep 2
    done
  done
}

CORE4="react:6 react_par:6 dag_sac:6 full_sac:6"
run_model_suite() {
  local tag="$1" mname="$2" workers="$3"
  shift 3
  mkdir -p "$ROOT/runs/$tag"
  for c in "$@"; do
    cp -f "$ROOT/runs/exp1_main_qwen27b/${c}__fixed_b0.jsonl" "$ROOT/runs/$tag/" 2>/dev/null || true
    CUDA_VISIBLE_DEVICES="$GPU2" "$PYTHON" "$ROOT/src/runner.py" \
      --corpus "$c" --split ablation --methods $CORE4 \
      --model "$mname" --tag "$tag" --workers "$workers" --concurrent-methods 3
    "$PYTHON" "$ROOT/src/evaluate.py" --tag "$tag"
  done
}

start_pair "$MODEL_Q25_32B" "qwen2.5-32b" 18440 18441 12288 0.94 24
export SAC_PORTS="18440,18441" SAC_MODEL="qwen2.5-32b"
run_model_suite "exp3_qwen25_32b" "qwen2.5-32b" 16 stark_prime stark_mag multihop_rag
stop_vllm

start_pair "$MODEL_Q3_14B" "qwen3-14b" 18442 18443 16384 0.90 64 --default-chat-template-kwargs '{"enable_thinking":false}'
export SAC_PORTS="18442,18443" SAC_MODEL="qwen3-14b"
run_model_suite "exp3_qwen3_14b" "qwen3-14b" 24 stark_prime stark_mag multihop_rag
stop_vllm

start_pair "$MODEL_Q35_9B" "qwen3.5-9b" 18446 18447 16384 0.90 64 --limit-mm-per-prompt '{"image":0,"video":0}' --default-chat-template-kwargs '{"enable_thinking":false}'
export SAC_PORTS="18446,18447" SAC_MODEL="qwen3.5-9b"
run_model_suite "exp3_qwen35_9b" "qwen3.5-9b" 24 stark_prime stark_mag multihop_rag
stop_vllm
