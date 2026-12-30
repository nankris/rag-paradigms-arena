# I Benchmarked 5 RAG Paradigms Head-to-Head on 120 Multi-Hop Questions. Plain Dense Vector Search Crushed Tree, Grep, and GraphRAG.

*Everyone on X says vector databases are dead — replace them with vectorless PageIndex trees, stateless grep agents, or GraphRAG. When I tested all five paradigms on 120 real HotpotQA multi-hop questions with the exact same Qwen3-4B generator, dense vector search beat every alternative by 18 to 30 F1 points while running up to 7× faster.*

---

## The short version

- **Controlled 5-way benchmark (`n = 120` HotpotQA multi-hop questions, `1,200` passages, `281` gold supporting facts, identical `Qwen/Qwen3-4B` FP16 generator, `k = 3`):**
- **Dense Vector RAG (`BAAI/bge-base-en-v1.5`) won across the board:** **86.0%** supporting-fact recall@3, **52.3%** token F1, **43.3%** exact match, **428** prompt tokens, and **0.57 seconds** end-to-end latency.
- **Hybrid RRF (BM25 + Dense)** finished second (`78.9%` SF recall, `48.8%` F1, `37.5%` EM, `0.55s`) — slightly below pure Dense because lexical BM25 noise occasionally displaced bridge passages.
- **Lightweight Entity-GraphRAG (`NetworkX` 2-hop)** trailed Dense by **−17.9 F1 points** (`34.5%` F1, `25.8%` EM, `52.1%` SF recall; 95% CI `[−26.6, −9.4]`).
- **Vectorless Hierarchical Tree RAG (PageIndex-style)** trailed Dense by **−24.7 F1 points** (`27.6%` F1, `18.3%` EM, `29.9%` SF recall; `[−34.3, −15.1]`), ran **2.6× slower** (`1.49s`), and spent **1.55× more prompt tokens** (`663`).
- **Stateless Agentic Grep/Read RAG** finished dead last — **−29.7 F1 points** below Dense (`22.7%` F1, `18.3%` EM, `31.6%` SF recall; `[−39.2, −19.9]`), burning **5.2× more prompt tokens** (`2,238`) and running **7.0× slower** (`3.98s`).

---

## Why test all five paradigms under one roof?

Over the past year, three loud counter-narratives emerged against standard vector RAG:
1. **"Ditch embeddings — use a Vectorless Tree (PageIndex-style)":** Build a hierarchical table of contents and let the LLM navigate branches directly.
2. **"Ditch indexes completely — use Stateless Agentic Grep/Read":** Let the LLM search raw documents with regex/keyword tool calls on the fly, just like a coding agent navigating a repo.
3. **"Flat chunks miss multi-hop links — use GraphRAG":** Extract entities and traverse 2-hop neighborhoods to connect bridge facts.

All three sound compelling in blog demos, yet they are rarely benchmarked on the **same frozen multi-hop dataset**, with the **same generator**, counting **navigation tokens and wall-clock latency honestly**.

---

## Main results (`n = 120` paired questions, 10,000 bootstrap draws)

| Paradigm | Supporting-Fact Recall@3 (95% CI) | Answer Token F1 (95% CI) | Exact Match (95% CI) | Prompt Tokens | Total Latency |
|---|---:|---:|---:|---:|---:|
| **Dense Vector (`BGE-base`)** | **86.0%** [81.4, 90.3] | **52.3%** [43.9, 60.5] | **43.3%** [34.2, 52.5] | **428** | 0.57 s |
| **Hybrid (`BM25 + BGE RRF`)** | 78.9% [74.0, 83.5] | 48.8% [40.7, 56.9] | 37.5% [29.2, 45.8] | 433 | 0.55 s |
| **Entity-Graph (`NetworkX` 2-hop)** | 52.1% [45.5, 58.8] | 34.5% [26.8, 42.3] | 25.8% [18.3, 34.2] | 488 | **0.51 s** |
| **Vectorless Tree (`PageIndex`-style)** | 29.9% [24.2, 35.6] | 27.6% [20.5, 35.0] | 18.3% [11.7, 25.8] | 663 | 1.49 s |
| **Stateless Agent (`Grep / Read`)** | 31.6% [25.4, 38.1] | 22.7% [16.0, 30.0] | 18.3% [11.7, 25.8] | 2,238 | 3.98 s |

![Accuracy across all five RAG paradigms](figures/b1_paradigms_accuracy.png)

![Cost and latency Pareto frontier](figures/b1_pareto_cost_latency.png)

---

## Where the 25-to-30-point collapse actually happens

The **Supporting-Fact Recall@3** column tells the entire story:

1. **Vectorless Tree (`29.9%` recall) and Stateless Grep (`31.6%` recall) fail at retrieval, not answer synthesis.** On multi-hop questions (where Passage B is connected to Passage A via an unmentioned bridge entity), a 4B model guessing regex terms or clicking summary titles misses **70%** of the gold evidence. Meanwhile, dense semantic embeddings retrieve **86.0%** of supporting facts in **14 milliseconds**.
2. **The hidden token and latency tax of agentic retrieval.** Stateless Grep/Read didn't just lose 30 F1 points — its multi-turn search/read loop burned **2,238 prompt tokens** (5.2× Dense's 428 tokens) and **3.98 seconds** per query (7× Dense's 0.57s).
3. **Why Lightweight GraphRAG landed in the middle (`52.1%` recall, `34.5%` F1).** Rule-based entity extraction and 2-hop NetworkX expansion ran in **0.7 milliseconds** and beat Tree/Grep cleanly (`+6.8` to `+11.8` F1), but missed aliases and paraphrases that dense embeddings matched effortlessly.

---

## When each paradigm actually makes sense

- **Default to Dense Vector (or Hybrid + Reranker) on general prose and multi-document QA.** It owns the Pareto frontier on accuracy, latency, and token cost — especially with small/medium models (`4B–8B`).
- **Use Vectorless Tree navigation only on deeply hierarchical single documents** (SEC 10-Ks, legal contracts, clinical manuals with clean section headings) paired with a strong frontier navigator model — not flat multi-document pools.
- **Use Stateless Grep/Read on exact-symbol corpora** (source code, stack traces, log files, SKU/part numbers) where exact string matching beats semantic similarity.

---

## Reproduce

Full frozen dataset (`b1_multihop_120.jsonl`), self-contained Colab GPU runner, raw 120-question summaries, and charts: [github.com/nankris/rag-paradigms-arena](https://github.com/nankris/rag-paradigms-arena).
