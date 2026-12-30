# RAG Paradigms Arena: Dense Vector vs. Hybrid RRF vs. Vectorless Tree vs. Stateless Grep/Read vs. Entity-GraphRAG (`Qwen3-4B` & `Qwen3-8B`)

A controlled, two-scale empirical benchmark comparing **five distinct Retrieval-Augmented Generation (RAG) paradigms** on **120 multi-hop questions** from HotpotQA (`1,200` passages, `281` gold supporting facts) across **two model scales (`Qwen/Qwen3-4B` FP16 and `Qwen/Qwen3-8B` 4-bit NF4)**, identical top-`k = 3` context budget, and **10,000-resample paired percentile bootstrap 95% confidence intervals**.

---

## Executive Summary

Does scaling the navigator/generator from `4B` to `8B` let *"vectorless tree indexing"*, *"stateless grep/read agents"*, or *"lightweight GraphRAG"* finally overtake dense vector search? **No — it splits them wide apart:**

1. **Dense Vector RAG (`BAAI/bge-base-en-v1.5`) won every single metric at BOTH scales:**
   - At `4B` FP16: **86.0%** SF recall@3, **52.3%** F1, **43.3%** EM, **428** prompt tokens, **0.57 s** latency.
   - At `8B` NF4: **86.0%** SF recall@3, **59.2%** F1 (`+6.8 pp` `[+0.7, +12.9]`), **48.3%** EM, **428** prompt tokens, **0.89 s** latency.
   - **A `4B` model with Dense Vectors (`52.3%` F1, `43.3%` EM, `0.57s`) beat an `8B` model with Vectorless Tree (`48.3%` F1, `37.5%` EM, `2.99s`), Entity-Graph (`37.5%` F1, `0.82s`), or Stateless Grep (`16.1%` F1, `6.43s`).**
2. **Vectorless Tree (`PageIndex`-style) is the single most scale-sensitive paradigm:** scaling `4B → 8B` more than doubled its supporting-fact recall (`29.9% → 62.8%`, **`+32.9 pp` `[+24.7, +41.2]`**), lifted F1 by **`+20.7 pp`** (`27.6% → 48.3%`), and vaulted it cleanly past Entity-Graph (`+10.7 F1` `[+1.4, +20.0]`)—yet it still trailed `8B` Dense Vector by **`−10.9 F1` `[−18.9, −3.0]`** at **2.1× the prompt tokens** (`910` vs `428`) and **3.4× the latency** (`2.99 s` vs `0.89 s`).
3. **Stateless Agentic `Grep / Read` actually regressed under `8B` 4-bit NF4 (`−14.0 pp` SF recall, `−6.6 pp` F1, `−8.3 pp` EM):** raw trace forensics reveal that `grep` actually found *more* matching snippets on `8B` (`94/120` vs `91/120`), yet **`39/94` (`41.5%`)** ended with **zero documents read** (vs `11/91`, `12.1%` on `4B` FP16) because 4-bit quantized `8B` broke the multi-turn `read_doc` tool-calling contract—burning **2,069 prompt tokens** (`4.8×` Dense) and **6.43 s/query** (`7.2×` Dense) for `16.1%` F1.

![4B vs 8B scaling across all five RAG paradigms](figures/b1_4b_vs_8b_scaling.png)

---

## Headline Results (`n = 120` Paired Multi-Hop Questions)

### Scale 1: `Qwen/Qwen3-4B` (FP16)

| Paradigm | Supporting-Fact Recall@3 (95% CI) | Answer Token F1 (95% CI) | Exact Match (95% CI) | Prompt Tokens | Total Latency (s) |
|---|---:|---:|---:|---:|---:|
| **Dense Vector (`BGE-base`)** | **86.0%** [81.4, 90.3] | **52.3%** [43.9, 60.5] | **43.3%** [34.2, 52.5] | **428** | 0.57 s |
| **Hybrid (`BM25 + BGE RRF`)** | 78.9% [74.0, 83.5] | 48.8% [40.7, 56.9] | 37.5% [29.2, 45.8] | 433 | 0.55 s |
| **Entity-Graph (`NetworkX` 2-hop)** | 52.1% [45.5, 58.8] | 34.5% [26.8, 42.3] | 25.8% [18.3, 34.2] | 488 | **0.51 s** |
| **Vectorless Tree (`PageIndex`-style)** | 29.9% [24.2, 35.6] | 27.6% [20.5, 35.0] | 18.3% [11.7, 25.8] | 663 | 1.49 s |
| **Stateless Agent (`Grep / Read`)** | 31.6% [25.4, 38.1] | 22.7% [16.0, 30.0] | 18.3% [11.7, 25.8] | 2,238 | 3.98 s |

### Scale 2: `Qwen/Qwen3-8B` (4-bit NF4)

| Paradigm | Supporting-Fact Recall@3 (95% CI) | Answer Token F1 (95% CI) | Exact Match (95% CI) | Prompt Tokens | Total Latency (s) |
|---|---:|---:|---:|---:|---:|
| **Dense Vector (`BGE-base`)** | **86.0%** [81.4, 90.3] | **59.2%** [51.0, 67.2] | **48.3%** [39.2, 57.5] | **428** | 0.89 s |
| **Hybrid (`BM25 + BGE RRF`)** | 78.9% [74.0, 83.5] | 54.9% [46.9, 63.1] | 42.5% [34.2, 51.7] | 433 | 0.87 s |
| **Vectorless Tree (`PageIndex`-style)** | 62.8% [56.3, 69.2] | 48.3% [40.1, 56.7] | 37.5% [29.2, 46.7] | 910 | 2.99 s |
| **Entity-Graph (`NetworkX` 2-hop)** | 52.1% [45.5, 58.8] | 37.5% [29.3, 46.1] | 31.7% [23.3, 40.0] | 488 | **0.82 s** |
| **Stateless Agent (`Grep / Read`)** | 17.6% [12.6, 23.1] | 16.1% [10.3, 22.3] | 10.0% [5.0, 15.8] | 2,069 | 6.43 s |

### Paired Scaling Deltas (`8B NF4 − 4B FP16`, 10,000 Bootstrap Resamples)

| Paradigm | Δ SF Recall@3 (95% CI) | Δ Answer F1 (95% CI) | Δ Exact Match (95% CI) |
|---|---:|---:|---:|
| **Dense Vector (`BGE-base`)** | `0.0 pp` (deterministic retriever) | **+6.8 pp** `[+0.7, +12.9]` | +5.0 pp `[−1.7, +11.7]` |
| **Hybrid (`BM25 + BGE RRF`)** | `0.0 pp` (deterministic retriever) | **+6.1 pp** `[+0.2, +12.0]` | +5.0 pp `[−1.7, +11.7]` |
| **Vectorless Tree (`PageIndex`)** | **+32.9 pp** `[+24.7, +41.2]` | **+20.7 pp** `[+11.0, +30.5]` | **+19.2 pp** `[+10.0, +28.3]` |
| **Entity-Graph (`NetworkX`)** | `0.0 pp` (deterministic retriever) | +3.1 pp `[−2.8, +9.2]` | +5.8 pp `[+0.0, +12.5]` |
| **Stateless Agent (`Grep/Read`)** | **−14.0 pp** `[−21.3, −6.7]` | −6.6 pp `[−13.7, +0.3]` | **−8.3 pp** `[−15.8, −1.7]` |

### Paired Contrasts on `Qwen3-8B` NF4 (`10,000` Bootstrap Resamples)

| Contrast (`8B NF4`) | Δ Answer F1 (95% CI) | Δ Exact Match (95% CI) |
|---|---:|---:|
| Dense − Hybrid RRF | +4.3 pp `[−1.7, +10.6]` | +5.8 pp `[+0.0, +11.7]` |
| **Dense − Vectorless Tree** | **+10.9 pp** `[+3.0, +18.9]` | **+10.8 pp** `[+4.2, +18.3]` |
| **Dense − Entity-Graph** | **+21.6 pp** `[+13.2, +30.4]` | **+16.7 pp** `[+8.3, +25.8]` |
| **Dense − Stateless Grep/Read** | **+43.1 pp** `[+34.6, +51.7]` | **+38.3 pp** `[+29.2, +47.5]` |
| **Vectorless Tree − Entity-Graph** | **+10.7 pp** `[+1.4, +20.0]` | +5.8 pp `[−3.3, +15.0]` |

![Accuracy across all five RAG paradigms at 4B](figures/b1_paradigms_accuracy.png)

![Cost and latency Pareto frontier across all five RAG paradigms](figures/b1_pareto_cost_latency.png)

---

## Repository Structure

```text
├── b1_multihop_120.jsonl              # Frozen 120 HotpotQA multi-hop questions (1,200 passages, 281 supporting facts)
├── b1_rag_arena_colab.py              # Self-contained Colab GPU runner (all 5 paradigms, 4B/8B, checkpointing, 10K bootstrap)
├── freeze.py                          # Reproducible HotpotQA dataset downloader & SHA-256 verifier
├── results/
│   ├── summary_120.json               # Full 120-question Qwen3-4B FP16 summary & all 10 pairwise bootstrap CIs
│   ├── summary_120_8b.json            # Full 120-question Qwen3-8B NF4 summary & all 10 pairwise bootstrap CIs
│   ├── summary_6.json                 # 6-question pilot summary
│   ├── manifest.json                  # 4B hardware, package, revision & SHA-256 manifest
│   └── manifest_8b.json               # 8B hardware, package, revision & SHA-256 manifest
├── figures/
│   ├── b1_4b_vs_8b_scaling.png        # 4B FP16 vs 8B NF4 scaling across all 5 paradigms (F1 & SF Recall)
│   ├── b1_paradigms_accuracy.png      # Supporting-fact recall, F1, and EM across all 5 paradigms
│   └── b1_pareto_cost_latency.png     # Prompt token & latency Pareto frontier
└── editorial/
    └── substack_b1_rag_arena.md       # Substack essay draft (updated with 4B + 8B findings)
```

---

## How to Reproduce

### Offline Verification (CPU, zero GPU/network)
```bash
pip install numpy networkx rank-bm25 regex
python -m py_compile b1_rag_arena_colab.py freeze.py
python b1_rag_arena_colab.py --self-test
```

### Full Colab GPU Run (T4 / L4 / A100)
```bash
pip install -q rank-bm25 networkx sentence-transformers bitsandbytes regex
python b1_rag_arena_colab.py --pilot                                 # 6-question smoke check (~2 min)
python b1_rag_arena_colab.py --model 4b --out /content/b1_out        # Full 120-question Qwen3-4B FP16 (~18 min on T4)
python b1_rag_arena_colab.py --model 8b --out /content/b1_8b_out     # Full 120-question Qwen3-8B NF4 (~30 min on T4)
```

---

## Limitations

- **Quantization confound on `8B`:** `Qwen3-4B` ran in `FP16`, while `Qwen3-8B` ran in `4-bit NF4` to fit cleanly on a `15.6 GB` Tesla T4. The `read_doc` tool-calling collapse in `8B` Stateless Grep (`39/94` empty reads despite grep hits) reflects the real-world fragility of quantized multi-turn tool calling and may improve on unquantized `BF16` `8B` or frontier models.
- **Corpus geometry:** Evaluates `10`-passage Wikipedia multi-hop pools (`k = 3`). Vectorless tree navigation performs best on deeply structured single long PDFs with clean tables of contents; stateless grep excels on exact-symbol corpora like source code and logs.
- **GraphRAG scope:** The Entity-Graph arm uses deterministic entity extraction + 2-hop NetworkX traversal rather than LLM community summarization (which is benchmarked separately in Phase B5).
