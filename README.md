# Beyond Tool Calling: Executable Search-as-Code for Retrieval on Semi-Structured Corpora

Code, evaluation reports, and LaTeX manuscript for our comparative study of **Search-as-Code (SaC)** against sequential, parallel, and plan/DAG-based retrieval agents (`Fixed`, `IRCoT`, `ReWOO`, `LLMCompiler`, `ReAct`, `ReAct-Par`, and `DAG-SaC`) over a shared eleven-primitive toolkit across four semi-structured benchmarks (**STaRK-Prime**, **STaRK-MAG**, **STaRK-Amazon**, and **MultiHop-RAG**; 1,010 queries).

## Repository Layout

```text
sac-react/
├── src/                        # Retrieval primitives, AST sandbox, agents, runner, evaluator
│   ├── env.py                  # BM25 + BGE-M3 + BGE-Reranker-v2-M3 + 11 retrieval primitives
│   ├── sandbox.py              # Safe AST-validated Python execution for DAG-SaC and SaC
│   ├── controllers.py          # All 8 retrieval paradigms + component ablations
│   ├── prompts.py              # Prompts for all paradigms & minimal-prompt ablation
│   ├── llm.py                  # OpenAI-compatible vLLM client
│   ├── runner.py               # Multi-threaded benchmark runner
│   ├── evaluate.py             # Evaluation metrics (nDCG@20, Hit@1, Hit@5, Recall@20, cost, latency)
│   ├── build_stark_and_mhr.py  # Dataset builder for STaRK-Prime and MultiHop-RAG
│   ├── build_stark_mag_amazon.py # Dataset builder for STaRK-MAG and STaRK-Amazon
│   ├── build_indices.py        # BM25, BGE-M3 dense, and graph index builder
│   └── test_c002.py            # Unit tests for primitives, sandbox, and controllers
├── scripts/                    # Reproducible experiment launchers (vLLM + runner + evaluator)
│   ├── run_exp1_main.sh        # Main 8-method comparison on Qwen3.5-27B (n=1,010, T=6)
│   ├── run_exp2_turns_latency.sh # Max-turn scaling T in {1,2,3,6,12} + latency profiling
│   ├── run_exp3_crossmodel.sh  # Cross-model scaling (Qwen3.5-9B, Qwen3-14B, Qwen2.5-32B)
│   └── run_exp4_ablation.sh    # Component ablations (Minimal prompt, DAG-SaC, No graph joins)
├── report/                     # Aggregated experiment results (JSON + Markdown)
└── paper/                      # Full IJCNN 2027 IEEEtran LaTeX source, figures, and PDF
    ├── main.tex                # 6-page IEEEtran conference manuscript
    ├── references.bib          # Bibliography (27 entries)
    ├── main.pdf                # Compiled 6-page paper PDF
    ├── make_ijcnn_figs.py      # Regenerates all vector figures from report/
    ├── Makefile                # Builds main.pdf (`make pdf`)
    └── figures/                # Vector PDF figures (Fig. 1–3)
```

## Quick Start

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest src/test_c002.py
```

Place or symlink `BAAI/bge-m3` and `BAAI/bge-reranker-v2-m3` under `models/bge-m3` and `models/bge-reranker-v2-m3` (or point `M_EMB` / `M_RR` in `src/env.py` to their HuggingFace IDs).

### 2. Build Datasets & Indices

```bash
python src/build_stark_and_mhr.py
STARK_SNAPSHOT_DIR=/path/to/stark/snapshot python src/build_stark_mag_amazon.py
python src/build_indices.py --corpora stark_prime stark_mag stark_amazon multihop_rag
```

### 3. Run Experiments

All scripts launch local vLLM servers (defaulting to HuggingFace model IDs, overridable via environment variables such as `MODEL_27B`, `PYTHON`, `VLLM`, and `CUDA_VISIBLE_DEVICES`):

```bash
bash scripts/run_exp1_main.sh
bash scripts/run_exp2_turns_latency.sh
bash scripts/run_exp3_crossmodel.sh
bash scripts/run_exp4_ablation.sh
```

### 4. Regenerate Figures & Compile Paper

```bash
python paper/make_ijcnn_figs.py
make -C paper pdf
```
