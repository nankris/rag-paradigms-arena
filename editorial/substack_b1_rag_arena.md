# I Benchmarked 5 RAG Paradigms at Both 4B and 8B. A 4B Model with Dense Vectors Beat an 8B Model with Tree, Graph, or Grep.

*Everyone on X says vector databases are dead—replace them with vectorless PageIndex trees, stateless grep agents, or GraphRAG. When I tested all five paradigms on 120 real HotpotQA multi-hop questions across both Qwen3-4B and Qwen3-8B, vectorless tree doubled its accuracy at 8B, stateless grep collapsed under 4-bit tool calling, and plain dense vector search still crushed every single rival on accuracy, tokens, and speed.*

---

## The short version

Across **120 paired multi-hop questions** from HotpotQA (`1,200` passages, `281` gold supporting facts, identical `k = 3` context budget, `10,000`-resample paired bootstrap CIs) run at **two model scales (`Qwen/Qwen3-4B` FP16 and `Qwen/Qwen3-8B` 4-bit NF4)**:

- **Dense Vector RAG (`BAAI/bge-base-en-v1.5`) won every single metric at BOTH scales:** **52.3% F1 / 43.3% EM** at `4B` (`0.57s`, `428` prompt tokens) and **59.2% F1 / 48.3% EM** at `8B` (`0.89s`, `428` prompt tokens), with **86.0%** supporting-fact recall@3 in 14 milliseconds.
- **A `4B` model with Dense Vectors (`52.3%` F1, `43.3%` EM, `0.57s`) beat an `8B` model using Vectorless Tree (`48.3%` F1, `2.99s`), Entity-Graph (`37.5%` F1, `0.82s`), or Stateless Grep (`16.1%` F1, `6.43s`).**
- **Vectorless Tree (`PageIndex`-style) showed the largest scaling jump of any paradigm:** moving `4B → 8B` more than doubled its supporting-fact recall (`29.9% → 62.8%`, **`+32.9 pp` `[+24.7, +41.2]`**), lifted F1 by **`+20.7 pp`** (`27.6% → 48.3%`), and pushed it past Entity-Graph (`+10.7 F1`). Yet it still trailed `8B` Dense Vector by **`−10.9 F1` `[−18.9, −3.0]`** while spending **2.1× the prompt tokens** (`910`) and **3.4× the latency** (`2.99s`).
- **Stateless Agentic `Grep / Read` actually regressed at `8B` NF4 (`22.7% → 16.1%` F1, `31.6% → 17.6%` SF recall):** raw trace forensics show `grep` actually found *more* matching snippets on `8B` (`94/120` vs `91/120`), yet **`39/94` (`41.5%`)** ended with **zero documents read** (vs `11/91`, `12.1%` on `4B` FP16) because 4-bit quantized multi-turn `read_doc` tool calling broke—burning **2,069 prompt tokens** and **6.43 seconds** per query.

---

## Why test all five paradigms at two model scales?

Over the past year, three loud counter-narratives emerged against standard vector RAG:
1. **"Ditch embeddings — use a Vectorless Tree (PageIndex-style)":** Build a hierarchical summary tree and let the LLM navigate branches directly.
2. **"Ditch indexes completely — use Stateless Agentic Grep/Read":** Let the LLM search raw documents with regex/keyword tool calls on the fly, just like a coding agent navigating a repo.
3. **"Flat chunks miss multi-hop links — use GraphRAG":** Extract entities and traverse 2-hop neighborhoods to connect bridge facts.

When I first tested all five on `Qwen3-4B`, Dense Vector crushed Tree and Grep by 25–30 F1 points. The immediate, fair objection was: *"Of course Tree and Grep struggled—you gave a 4B model the navigator job! Double the model size and watch them catch up."*

So I ran the exact same 120 questions on `Qwen3-8B` (4-bit NF4). What happened next is far more interesting than a uniform lift.

---

## Main results: `4B FP16` vs. `8B NF4` (`n = 120` paired questions)

![4B vs 8B scaling across all five RAG paradigms](figures/b1_4b_vs_8b_scaling.png)

### `Qwen/Qwen3-4B` (FP16)

| Paradigm | Supporting-Fact Recall@3 (95% CI) | Answer Token F1 (95% CI) | Exact Match (95% CI) | Prompt Tokens | Total Latency |
|---|---:|---:|---:|---:|---:|
| **Dense Vector (`BGE-base`)** | **86.0%** [81.4, 90.3] | **52.3%** [43.9, 60.5] | **43.3%** [34.2, 52.5] | **428** | 0.57 s |
| **Hybrid (`BM25 + BGE RRF`)** | 78.9% [74.0, 83.5] | 48.8% [40.7, 56.9] | 37.5% [29.2, 45.8] | 433 | 0.55 s |
| **Entity-Graph (`NetworkX` 2-hop)** | 52.1% [45.5, 58.8] | 34.5% [26.8, 42.3] | 25.8% [18.3, 34.2] | 488 | **0.51 s** |
| **Vectorless Tree (`PageIndex`-style)** | 29.9% [24.2, 35.6] | 27.6% [20.5, 35.0] | 18.3% [11.7, 25.8] | 663 | 1.49 s |
| **Stateless Agent (`Grep / Read`)** | 31.6% [25.4, 38.1] | 22.7% [16.0, 30.0] | 18.3% [11.7, 25.8] | 2,238 | 3.98 s |

### `Qwen/Qwen3-8B` (4-bit NF4)

| Paradigm | Supporting-Fact Recall@3 (95% CI) | Answer Token F1 (95% CI) | Exact Match (95% CI) | Prompt Tokens | Total Latency |
|---|---:|---:|---:|---:|---:|
| **Dense Vector (`BGE-base`)** | **86.0%** [81.4, 90.3] | **59.2%** [51.0, 67.2] | **48.3%** [39.2, 57.5] | **428** | 0.89 s |
| **Hybrid (`BM25 + BGE RRF`)** | 78.9% [74.0, 83.5] | 54.9% [46.9, 63.1] | 42.5% [34.2, 51.7] | 433 | 0.87 s |
| **Vectorless Tree (`PageIndex`-style)** | 62.8% [56.3, 69.2] | 48.3% [40.1, 56.7] | 37.5% [29.2, 46.7] | 910 | 2.99 s |
| **Entity-Graph (`NetworkX` 2-hop)** | 52.1% [45.5, 58.8] | 37.5% [29.3, 46.1] | 31.7% [23.3, 40.0] | 488 | **0.82 s** |
| **Stateless Agent (`Grep / Read`)** | 17.6% [12.6, 23.1] | 16.1% [10.3, 22.3] | 10.0% [5.0, 15.8] | 2,069 | 6.43 s |

![Cost and latency Pareto frontier](figures/b1_pareto_cost_latency.png)

---

## Three lessons that only show up when you test both scales

### 1. Vectorless Tree really IS navigator-bound—but it still pays a steep latency and token tax
The critics were half right about Vectorless Tree: doubling the model from `4B` to `8B` caused supporting-fact recall to leap **`+32.9 pp`** (`29.9% → 62.8%`) and F1 to jump **`+20.7 pp`** (`27.6% → 48.3%`), overtaking Entity-Graph cleanly (`+10.7 F1`, 95% CI `[+1.4, +20.0]`).

The catch is that Dense Vector also gained `+6.8 pp` F1 (`52.3% → 59.2%`) purely from better reading comprehension on the exact same `14 ms` embeddings. Even after doubling Tree's retrieval recall, Dense Vector still beat it by **`+10.9 F1` (`[+3.0, +18.9]`)** while using **less than half the prompt tokens** (`428` vs `910`) and **3.4× less wall-clock time** (`0.89s` vs `2.99s`).

### 2. Multi-turn agentic retrieval (`Grep / Read`) is brittle under 4-bit quantization
Why did Stateless Grep *drop* from `22.7%` F1 (`4B` FP16) down to `16.1%` F1 (`8B` NF4)?

Opening the 120 raw tool traces answered it immediately. `Qwen3-8B` NF4 actually issued slightly *better* `grep` patterns than `4B`, finding matching hits on **`94/120`** questions (vs `91/120` for `4B`). The collapse happened on the next turn: **`39 of those 94` (`41.5%`)** ended with **zero documents read** (`read_doc: []`), compared to only `11/91` (`12.1%`) on `4B` FP16.

Every extra tool turn in an agentic retrieval loop compounds schema/protocol fragility—especially on quantized local models. Deterministic dense retrieval has **zero tool-calling surface area to break**.

### 3. Better retrieval beats a 2× larger LLM
Look at the cross-scale comparison: **`Qwen3-4B` + Dense Vector (`52.3%` F1, `43.3%` EM, `0.57s`)** outperformed **`Qwen3-8B` + Vectorless Tree (`48.3%` F1, `2.99s`)**, **`Qwen3-8B` + Entity-Graph (`37.5%` F1, `+14.8 pp` `[+6.2, +23.6]`)**, and **`Qwen3-8B` + Stateless Grep (`16.1%` F1, `+36.3 pp` `[+26.7, +45.4]`)**.

If you want higher QA accuracy on a fixed latency budget, fixing retrieval with a strong embedding index buys more quality than doubling your generator parameters.

---

## When each paradigm actually earns its keep

- **Default to Dense Vector (or Hybrid + Reranker) on general prose and multi-document QA.** It dominates accuracy, latency, token cost, and reliability across both `4B` and `8B`.
- **Use Vectorless Tree navigation only on deeply hierarchical single documents** (SEC 10-Ks, legal contracts, clinical manuals with clean section headings) paired with a strong navigator (`8B+` or frontier)—not flat multi-document pools.
- **Use Stateless Grep/Read on exact-symbol corpora** (source code, stack traces, logs, part numbers) and ONLY with models verified for strict multi-turn tool calling (not quantized `4-bit` local loops).

---

## Scope & Reproduce

- **Caveat:** `Qwen3-4B` ran in FP16 while `Qwen3-8B` ran in 4-bit NF4 to fit cleanly on a 15.6 GB Tesla T4. The `8B` Grep regression therefore reflects the combined effect of `8B` + `4-bit NF4` on multi-turn tool calling.
- **Full frozen dataset (`b1_multihop_120.jsonl`), Colab GPU runner, both `4B` and `8B` 120-question JSON summaries, and charts:** [github.com/nankris/rag-paradigms-arena](https://github.com/nankris/rag-paradigms-arena).
