#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python3}"
VLLM="${VLLM:-vllm}"
MODEL_27B="${MODEL_27B:-Qwen/Qwen3.5-27B}"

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
}
trap stop_vllm EXIT INT TERM

for pair in "${GPU0}:18434" "${GPU1}:18435"; do
  g="${pair%%:*}"; p="${pair##*:}"
  CUDA_VISIBLE_DEVICES="$g" "$VLLM" serve "$MODEL_27B" \
    --served-model-name "qwen3.5-27b" --dtype bfloat16 --max-model-len 16384 \
    --gpu-memory-utilization 0.92 --max-num-seqs 48 \
    --limit-mm-per-prompt '{"image":0,"video":0}' \
    --default-chat-template-kwargs '{"enable_thinking":false}' \
    --generation-config vllm --disable-uvicorn-access-log \
    --host 127.0.0.1 --port "$p" > "$ROOT/logs/vllm_exp4_${p}.log" 2>&1 &
  VLLM_PIDS+=("$!")
done

for p in 18434 18435; do
  for i in $(seq 1 240); do
    curl -sf "http://127.0.0.1:${p}/health" > /dev/null && break
    if [ "$i" -eq 240 ]; then tail -n 40 "$ROOT/logs/vllm_exp4_${p}.log"; exit 1; fi
    sleep 2
  done
done

export SAC_PORTS="18434,18435"
export SAC_MODEL="qwen3.5-27b"
TAG="exp4_ablation_qwen27b"
mkdir -p "$ROOT/runs/$TAG"

for c in stark_prime stark_mag multihop_rag; do
  for m in fixed_b0 react_b6 react_par_b6 dag_sac_b6 full_sac_b6; do
    cp -f "$ROOT/runs/exp1_main_qwen27b/${c}__${m}.jsonl" "$ROOT/runs/$TAG/" 2>/dev/null || true
  done
done

for corpus in stark_prime stark_mag; do
  CUDA_VISIBLE_DEVICES="$GPU2" "$PYTHON" "$ROOT/src/runner.py" \
    --corpus "$corpus" --split ablation \
    --methods full_sac_naive:6 full_sac_no_graph:6 \
    --model qwen3.5-27b --tag "$TAG" --workers 20 --concurrent-methods 2
  "$PYTHON" "$ROOT/src/evaluate.py" --tag "$TAG"
done

CUDA_VISIBLE_DEVICES="$GPU2" "$PYTHON" "$ROOT/src/runner.py" \
  --corpus multihop_rag --split ablation \
  --methods full_sac_naive:6 \
  --model qwen3.5-27b --tag "$TAG" --workers 20 --concurrent-methods 1
"$PYTHON" "$ROOT/src/evaluate.py" --tag "$TAG"
