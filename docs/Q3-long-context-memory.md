# Q3 — Long context and memory on 16GB VRAM + 32GB RAM

**Stack this report is written for:** Windows PC, 16GB VRAM, 32GB RAM; Ollama; Open WebUI v0.13.x; Docling Serve; Sovereign / Long Document pipes; `gemma4:26b` (Google Gemma 4 26B-A4B MoE), `nemotron-3.5-bolt:e4b`, `nemotron-3.5-lightning`. Tutorial already sets `OLLAMA_CONTEXT_LENGTH=16384`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`, `OLLAMA_NUM_PARALLEL=1`.

Every numeric claim is tagged **[sourced]** (paper, official docs, or model card) or **[estimate]** (architecture math or engineering judgment). Gains measured on Gemini/GPT-class APIs do **not** transfer 1:1 to a 4B-active local MoE.

---

## Verdict (do this)

On this box, advertised 128K–1M windows are not usable context. Ollama will give a 16GB card **4,096 tokens unless you override it** ([sourced: Ollama context-length docs](https://docs.ollama.com/context-length)). Keep **16,384 as the daily default**. Treat **32,768 as a measured experiment** on Bolt or a QAT Gemma load, not as a default for `gemma4:26b`.

Split work by job:

| Job | Mechanism |
| --- | --- |
| “What does this PDF say about X?” | Open WebUI RAG: hybrid BM25+dense + allied reranker, Top K 20–50 then Top K Reranker 5 |
| Whole-document glossary, summary, timeline, check-every-item | Existing Long Document pipe (3,500-word chunks / 200 overlap) — do not replace with RAG |
| Multi-day preferences | Open WebUI Memory (User vs Context types); leave Mem0/Letta/Zep off until Memory is boring |
| Long chat that hits the wall | Context Compaction with threshold **~12,000** (not the 80,000 default) |

Do **not** install BAAI BGE, Qwen embed/rerank, Mixedbread **rerank v2** (Qwen2), or Snowflake **arctic-embed-*-v2.0** (BGE-M3-retromae).

---

## 1. RAG vs stuffing the window (2024–2026)

### What the benchmarks actually measure

**Needle-in-a-haystack is solved and misleading.** RULER (NVIDIA, COLM 2024, [arXiv:2404.06654](https://arxiv.org/abs/2404.06654)) evaluated 17 models that all claimed ≥32K. Vanilla NIAH stayed near perfect while almost every model collapsed on multi-hop tracing and aggregation; **only about half still looked satisfactory at 32K** [sourced]. Yi-34B claimed 200K and scored 100% on vanilla NIAH at 128K, but its 13-task mean fell from 93.3% at 4K to 77.3% at 128K, with an effective length of 32K [sourced].

**NoLiMa** (Adobe Research, ICML 2025, [arXiv:2502.05167](https://arxiv.org/abs/2502.05167)) removes the lexical shortcut. At 32K, **11 of 13 models that claimed ≥128K fell below 50% of their own short-context score**. GPT-4o: 99.3% short → 69.7% at 32K, effective length **8K** (85% of baseline). Most open 70B-class models had effective length **≤2K** [sourced].

**Lost in the Middle** (Liu et al., TACL 2024, [arXiv:2307.03172](https://arxiv.org/abs/2307.03172)): GPT-3.5-Turbo on 20-document QA was **75.8% / 53.8% / 63.2%** with the answer at start / middle / end [sourced]. Frontier 2025–2026 models flatten the U-curve on lexical NIAH and still show it on semantic or distractor tasks.

**Context Rot** (Chroma, July 2025, Hong, Troynikov, Huber): 18 frontier models including GPT-4.1, Claude 4, Gemini 2.5. Performance declined with input length on every model, including a trivial repeated-words copy task. Distractors compound; a shuffled incoherent haystack beat a coherent essay on all 18 models. On LongMemEval, focused ~300-token prompts beat full ~113k-token histories [sourced].

**LongBench v2** (Bai et al., ACL 2025, [arXiv:2412.15204](https://arxiv.org/abs/2412.15204)): 503 multiple-choice items, 8k–2M words (median 54k, mean 104k). Human experts 53.7% in 15 minutes. Best direct-answer model 50.1%; o1-preview 57.7%. Open 7B–9B models ~30%. Models beat humans below 32k and lag in the 32k–128k band [sourced]. Gemma 4 26B and Nemotron Lightning are not in that table; treat ~30% on this benchmark as the small-model prior **[estimate]**.

### RAG vs long-context head-to-heads

Li, Li, Zhang, Mei, Bendersky (Google DeepMind, EMNLP 2024 Industry, [arXiv:2407.16833](https://arxiv.org/abs/2407.16833)), Gemini-1.5-Pro / GPT-4o / GPT-3.5-Turbo, LongBench + InfiniteBench:

| Result | Number | Tag |
| --- | --- | --- |
| LC minus RAG (Gemini-1.5-Pro) | +7.6 points | sourced |
| LC minus RAG (GPT-4o) | +13.1 points | sourced |
| LC minus RAG (GPT-3.5-Turbo) | +3.6 points | sourced |
| RAG vs LC identical answers | 63% of queries | sourced |
| Score difference &lt; 10 | 70% of queries | sourced |
| RAG token cost vs always-LC | ~17% of LC tokens | sourced |
| Self-Route cost vs always-LC | −65% Gemini-1.5-Pro, −39% GPT-4o | sourced |
| Self-Route vs LC quality | −2.2 Gemini, −0.2 GPT-4o, +1.7 GPT-3.5 | sourced |

**Translation to 16GB.** Those LC wins assume the *whole document actually fits and is used*. Here a 100-page PDF is ~50k–80k tokens and will not fit in 16k. RAG (or the Long Document pipe) is not a compromise; it is the only complete-coverage path. Self-Route is already what the Sovereign agent does: `search_document` first, whole-document pass when the job needs every page.

Li, Cao, Ma, Sun ([arXiv:2501.01880](https://arxiv.org/abs/2501.01880)): LC wins on Wikipedia-style QA; **summarization-based retrieval matches LC**; chunk RAG lags; RAG wins on dialogue and general queries [sourced]. That supports the Long Document pipe’s global-summary-then-extract design.

**Practical rule for this PC**

- Factoid over a corpus → RAG + hybrid + rerank.
- Whole-document extraction / check → map/merge (already shipped).
- Short file that fits with history (roughly &lt;8k tokens of text) → Full Context / “Always Use Full Text”.
- Do not raise `num_ctx` to “use the 256K window.” Effective length on NoLiMa/RULER is a small fraction of the card, and VRAM will spill first.

---

## 2. What `num_ctx` actually costs

### Ollama default trap

[Ollama context-length docs](https://docs.ollama.com/context-length) (verified Dec 2026):

| Detected VRAM | Default `num_ctx` |
| --- | --- |
| &lt; 24 GiB | **4,096** |
| 24–48 GiB | 32,768 |
| ≥ 48 GiB | 262,144 |

A 16GB card is in the 4k bucket. Ollama’s own RAG/web-search advice is **≥64,000**, which this GPU cannot hold for `gemma4:26b`. `ollama show` prints the **model maximum** (256K / 128K / 1M), not the allocated window. Confirm with `ollama ps` — the `CONTEXT` column is the truth.

**How to set it**

1. User env (already in the tutorial): `OLLAMA_CONTEXT_LENGTH=16384`. Restart Ollama *and* kill leftover `llama-server.exe`.
2. Open WebUI: **Settings → Models** (admin) → pencil on the model → **Advanced Params → Context Length**. Open WebUI docs say raise this to **8192+ (rather, more than 16000)** for RAG and web search ([docs.openwebui.com RAG page](https://docs.openwebui.com/features/chat-conversations/rag)).
3. Per-request `options.num_ctx` from a client. The Sovereign pipe does **not** currently send `num_ctx`; it inherits the server default. Keep the env var.

If both OWUI Advanced Params and `OLLAMA_CONTEXT_LENGTH` are set, the request-level value wins for that model. Set both to 16384 so a chat that bypasses the model editor cannot silently drop to 4k.

### KV-cache formula

Dense full-attention transformer (bytes):

```
KV = 2 × n_layers × n_kv_heads × head_dim × seq_len × bytes_per_elem
```

`2` is key+value. `bytes_per_elem` ≈ 2 for fp16/bf16, ≈ 1 for `q8_0`, ≈ 0.5 for `q4_0`. Flash attention is **required** for quantized KV in Ollama; `q8_0` + flash off → HTTP 500 on Gemma (tutorial §1.5, [sourced in-repo]).

Hybrid sliding-window: local layers cap at the window; only global (or attention) layers grow with `seq_len`.

`OLLAMA_NUM_PARALLEL=2` **reserves two full KV arenas**. Tutorial measured ~90 tok/s → ~50 tok/s on this class of box. Keep `1`.

### Gemma 4 26B-A4B (the main chat model)

Official card ([gemma.ai model card](https://gemma.ai/models/gemma-4/model-card.md), Raschka notes, HF config):

| Property | Value | Tag |
| --- | --- | --- |
| Total / active params | 25.2B / 3.8B (top-8 of 128 + 1 shared) | sourced |
| Layers | 30 = 25 sliding-window + 5 global (5:1, last layer global) | sourced |
| Claimed context | 256K | sourced |
| Sliding window | 1,024 tokens | sourced |
| Local GQA | 16 Q / 8 KV, head dim 256 | sourced |
| Global GQA | 16 Q / 2 KV, head dim 512, K=V, p-RoPE p=0.25 | sourced |
| Google’s claimed global-KV saving | **37.5%** (K=V + p-RoPE) | sourced (Gemma 4 report) |
| Open engines (llama.cpp / vLLM / Ollama) | Still store full K **and** V (1024 values/head/token); saving **not** realized | sourced ([arXiv:2611.23035](https://arxiv.org/html/2611.23035v2)) |

**KV math for 26B-A4B, open engines, local cache already full (≥1,024 tokens):**

Local (capped): `2 × 25 × 8 × 256 × 1024 × bytes` = **200 MiB fp16 / ~100 MiB q8_0** (constant after 1k).

Global: `2 × 5 × 2 × 512 × seq × bytes` = **20 KiB × seq (fp16)** / **10 KiB × seq (q8_0)**.

| `num_ctx` | Global KV fp16 | Total KV fp16 | Total KV q8_0 | Tag |
| --- | --- | --- | --- | --- |
| 4,096 | 80 MiB | ~280 MiB | ~140 MiB | calc from sourced arch |
| 8,192 | 160 MiB | ~360 MiB | ~180 MiB | calc |
| **16,384** | **320 MiB** | **~520 MiB** | **~260 MiB** | calc |
| 32,768 | 640 MiB | ~840 MiB | ~420 MiB | calc |
| 65,536 | 1.25 GiB | ~1.45 GiB | ~0.73 GiB | calc |
| 131,072 | 2.50 GiB | ~2.70 GiB | ~1.35 GiB | calc |
| 262,144 | 5.00 GiB | ~5.20 GiB | ~2.60 GiB | calc |

Add **[estimate] 0.5–1.5 GiB** compute/activation buffers.

**Weights vs 16GB**

- Google **QAT Q4_0** language checkpoint: **14.4 GB** + **1.19 GB** vision projector ([sourced, Google GGUF repo, Nov 2026]). Text-only QAT leaves ~1.6 GB on a 16GB card — enough for 16k q8_0 KV, tight for 32k.
- Community Q4_K_M: **~15.9 GB** weights. Fits 16GB only with expert/CPU spill.
- Ollama `gemma4:26b` download is commonly listed **16–19 GB** depending on tag. Confirm with `ollama ps` after load.

**Practical `num_ctx` for Gemma 4 26B on 16GB:** **16,384** default. **32,768** only on QAT text-only + `q8_0` + `NUM_PARALLEL=1` + nothing else in VRAM, verified with `ollama ps` showing 100% GPU. 64k+ forces CPU KV or expert offload and will feel like a different, slower machine.

Sliding-window **does** cap 25/30 layers at 1,024 tokens — that is why KV at 256K is ~5 GiB fp16 instead of tens of GiB. It does **not** make 256K free. The five global layers still grow linearly, and they are the ones that carry long-range state. NoLiMa-style associative retrieval will still rot.

### Nemotron 3.5 Lightning and Bolt

Lightning (NVIDIA, OpenMDW-1.1): 30B total / ~3B active, hybrid Mamba-2 + MoE + a **small number of attention layers**, claimed **1M** context, 256K often used as the single-GPU default [sourced: NVIDIA research page / vLLM day-0 post]. Community layer counts say on the order of **6 attention / 46 Mamba-2 of 52** [sourced: widely repeated; confirm on the GGUF `config`]. Mamba state is **per-sequence, not per-token**. Attention KV is the only term that grows.

**[estimate]** if 6 attention layers × 2 KV heads × 128 dim × fp16: ~6 KB/token → **~96 MB at 16k, ~384 MB at 64k, ~6 GB at 1M**. If 8 KV heads: ~4× those numbers. Either way, Lightning’s KV is cheap compared with Gemma’s global layers; the blocker is **weight size (~15–25 GB depending on quant)**, which already spills on 16GB. Raising Lightning `num_ctx` from 16k to 32k is almost free in KV and expensive in the existing offload. Use Lightning for long agent traces only if you accept RAM offload.

Bolt `nemotron-3.5-bolt:e4b` is ~7.9 GB in this stack, claimed 128K. Plenty of VRAM headroom. **16k–32k is comfortable [estimate]; 64k is the first number worth measuring.**

### Gemma 4 effective context (quality, not VRAM)

There is no public RULER/NoLiMa table for Gemma 4 26B as of this writing. Priors:

- Sliding-window 1024 + 5 global layers ⇒ local layers cannot see past 1k except via the global residual stream **[sourced architecture]**.
- NoLiMa effective lengths for strong API models are 2k–8k **[sourced]**.
- **[estimate]** usable associative retrieval for Gemma 4 26B locally: **8k–16k**, with a U-curve inside that window. Do not plan products around 64k quality.

---

## 3. Retrieval quality: contextual chunks, hybrid, rerankers

### Anthropic Contextual Retrieval (Sep 2024)

[Introducing Contextual Retrieval](https://www.anthropic.com/news/contextual-retrieval) — prepend a short model-written situating prefix to every chunk before embedding **and** before BM25:

| Recipe | Top-20 failure rate | Reduction |
| --- | --- | --- |
| Plain embeddings | 5.7% | — |
| Contextual embeddings | 3.7% | **35%** |
| Contextual embeddings + contextual BM25 | 2.9% | **49%** |
| Above + rerank | 1.9% | **67%** |

All **[sourced]** on Anthropic’s corpora (code, fiction, ArXiv, science) with Gemini embeddings + Claude 3 Haiku prefixes (~50–100 tokens). **Your gain will be smaller** on already well-headed docs and with a 4B-active generator **[estimate: 10–30% failure reduction if you only add heading prefixes; 30–50% if you generate true contextual prefixes with Bolt]**.

Cheap local substitute that needs no extra LLM pass: keep Docling headings, page numbers, and filenames in the chunk text (OWUI **Hybrid Search Enriched Texts** / `ENABLE_RAG_HYBRID_SEARCH_ENRICHED_TEXTS`). That is “contextual BM25-lite.”

### Hybrid BM25 + dense

OWUI hybrid is BM25 + vector, optional CrossEncoder, then `RAG_TOP_K_RERANKER`. Anthropic’s 49% figure is the stacked effect of *contextualized* BM25+dense, not BM25 bolted onto vanilla chunks. Independent IR: hybrid typically recovers **5–15 point nDCG** on keyword-heavy queries (part numbers, names, citations) vs dense alone **[estimate; standard IR, not re-measured here]**.

### Embedding / reranker origin and license audit

**Avoid (Chinese lab, or weights derived from one)**

| Model | Why |
| --- | --- |
| BAAI `bge-*`, `bge-reranker-*`, `bge-m3` | BAAI, Beijing. OWUI docs still cite `BAAI/bge-reranker-v2-m3` as the example — do not paste it. |
| Alibaba `Qwen*`-embed / Qwen3-Reranker / GTE-Qwen | Alibaba. |
| Mixedbread **`mxbai-rerank-*-v2`** | Apache 2.0, Mixedbread (Germany), **base = Qwen2** (HF `qwen2` tag). Origin rule beats license. |
| Snowflake **`arctic-embed-l-v2.0` / `m-v2.0`** | Apache 2.0, Snowflake (US), **built on `BAAI/bge-m3-retromae`** (model card + [arXiv:2412.04506](https://arxiv.org/abs/2412.04506)). |
| `intfloat/multilingual-e5-*` (Microsoft, but often paired with BGE recipes) | Not Chinese; listed so it is not confused with BGE. Fine if you need it. |

**Use (US/allied, permissive, small enough for this PC)**

| Role | Model | Origin | License | Size | Notes |
| --- | --- | --- | --- | --- | --- |
| **Default embed (Ollama)** | `nomic-embed-text` (`nomic-ai/nomic-embed-text-v1.5`) | Nomic AI, US | Apache 2.0 | ~137M, 768-d, 8k | OWUI-recommended via Ollama. Prefixes: `search_query:` / `search_document:`. Put those in **Query Prefix** / **Content Prefix**. |
| Embed (ST, English) | `ibm-granite/granite-embedding-english-r2` | IBM, US | Apache 2.0 | 149M, 768-d, 8k | ModernBERT. Enterprise data governance. |
| Embed (ST, smaller) | `ibm-granite/granite-embedding-small-english-r2` | IBM | Apache 2.0 | 47M, 384-d | CPU-friendly. |
| Embed (Google) | `google/embeddinggemma-300m` | Google | Gemma ToU (not Apache) | 300M, 768-d, 2k | Allied. Gated ToU. EmbeddingGemma **2** is Apache 2.0 / 740M — larger than needed. |
| Embed (DE, English BERT) | `mixedbread-ai/mxbai-embed-large-v1` | Mixedbread, Germany | Apache 2.0 | 335M, 1024-d, 512 tok | BERT-large family, **not** Qwen/BGE weights. Short context (512). |
| Embed (Snowflake v1 only) | `Snowflake/snowflake-arctic-embed-l` (v1, **not v2**) | Snowflake, US | Apache 2.0 | 303M | v1 is independent of BGE-M3. |
| **Default rerank** | `ibm-granite/granite-embedding-reranker-english-r2` | IBM, US | Apache 2.0 | 149M ModernBERT | CrossEncoder. Fits ST engine. ~600 MB. |
| Rerank alt | `mixedbread-ai/mxbai-rerank-base-v1` (or `large-v1`) | Mixedbread, DE | Apache 2.0 | encoder, 512 tok | **v1 only.** |
| NVIDIA embed | `nvidia/llama-nemotron-embed-1b-v2` | NVIDIA, Llama 3.2 | OpenMDW-1.1 + Llama 3.2 | ~1B, 8k | Commercial OK. Heavy next to nomic; skip unless you need multilingual 8k. |
| NVIDIA rerank | `nvidia/llama-nemotron-rerank-1b-v2` | NVIDIA, Llama 3.2 | OpenMDW-1.1 + Llama 3.2 | ~1B, 8k | Same: quality, but 1B CrossEncoder will jostle VRAM. |

**Licensed but awkward**

| Model | Origin | License | Call |
| --- | --- | --- | --- |
| `jinaai/jina-reranker-v2-base-multilingual` | Jina (Berlin), now Elastic | **CC-BY-NC-4.0** | Personal research only. Not for a stack you might share or commercialize. 278M XLM-R. |
| `nvidia/NV-Embed-v2` | NVIDIA, Mistral-7B | **CC-BY-NC-4.0** | Too big (7B) and NC. |
| Cohere Embed / Rerank v3–v4 | Cohere, Canada | API / proprietary; Command A open weights are CC-BY-NC | No local Apache weights. Skip. |

**Recommended pair for Open WebUI on this machine**

1. Embedding engine **Ollama**, model **`nomic-embed-text`**, prefixes filled in.
2. Hybrid Search **on**, reranking engine **Default (SentenceTransformers)**, model **`ibm-granite/granite-embedding-reranker-english-r2`**.
3. Keep the reranker on CPU or accept a brief GPU hiccup; 149M is small next to Gemma.

---

## 4. Docling `HybridChunker` vs Open WebUI

**What HybridChunker is** ([Docling chunking docs](https://docling-project.github.io/docling/concepts/chunking/)): hierarchical layout chunks (headings, captions, tables), then tokenizer-aware split of oversized nodes and merge of undersized siblings that share headings (`merge_peers=True`). Table headers can be repeated into each table fragment (`repeat_table_header=True`). Tokenizer **must** match the embedding model.

**What Open WebUI actually does today:** Docling Serve is an **extraction** engine (`CONTENT_EXTRACTION_ENGINE=docling`, already set in `start-open-webui.cmd`). After conversion, OWUI runs **its own** splitter: `character` (default RecursiveCharacterTextSplitter), `token` (tiktoken), or `token_transformers`. GitHub discussion **[#25141](https://github.com/open-webui/open-webui/discussions/25141)** (28 May 2026) proposed delegating chunking to `POST /v1/chunk/hybrid/file`. That is an idea, not a merged feature. **HybridChunker is not wired into OWUI v0.13.x.**

**What to do**

- Keep Docling for PDF/DOCX layout (you already do).
- In **Settings → Documents**: Text Splitter **token**; Markdown Header Splitting **on**; Chunk Size **512–1024**; Overlap **50–100**; Chunk Min Size Target ~half of chunk size so heading crumbs merge.
- For glossary/summary jobs, ignore OWUI chunks entirely — `lib/glossary_engine.py` uses 3,500-word windows, which is the right grain for generation, not for embedding.

A future opt-in `DOCLING_CHUNKER_ENABLED` would be a real upgrade for Knowledge RAG (heading-aware chunks + page metadata). Do not build a sidecar until OWUI grows the hook, unless Knowledge quality is the bottleneck after hybrid+rerank.

---

## 5. Open WebUI v0.13.x — exact control names

Verified against [docs.openwebui.com RAG](https://docs.openwebui.com/features/chat-conversations/rag), [Knowledge](https://docs.openwebui.com/features/workspace/knowledge), [Memory](https://docs.openwebui.com/features/chat-conversations/memory), [env-configuration](https://docs.openwebui.com/reference/env-configuration/), [context-window / compaction](https://docs.openwebui.com/troubleshooting/context-window/), and [RAG troubleshooting](https://docs.openwebui.com/troubleshooting/rag). Names below are the **Admin UI labels**; env vars in parentheses. Most RAG vars are `ConfigVar`: the database wins after first boot unless `ENABLE_PERSISTENT_CONFIG=False`. **Set these in the Admin UI**, not only in the start script.

### Settings → Documents (admin)

| UI name | Env | Default | Set to |
| --- | --- | --- | --- |
| Content Extraction Engine | `CONTENT_EXTRACTION_ENGINE` | empty (built-in) | **docling** (already) |
| Text Splitter | `RAG_TEXT_SPLITTER` | `character` | **token** |
| Chunk Size | `CHUNK_SIZE` | 1024 | **512–1024** (tokens, once splitter is token) |
| Chunk Overlap | `CHUNK_OVERLAP` | 100 | **64–100** |
| Chunk Min Size Target | (Documents UI) | 0 | **~256–512** if markdown split is on |
| Markdown Header Text Splitter | | off | **On** |
| Embedding Model Engine | `RAG_EMBEDDING_ENGINE` | empty = SentenceTransformers | **Ollama** |
| Embedding Model | `RAG_EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | **`nomic-embed-text`** |
| Query Prefix / Content Prefix | | empty | **`search_query: `** / **`search_document: `** for Nomic |
| Full Context Mode / Always Use Full Text | `RAG_FULL_CONTEXT` | False | **Off** (see below) |
| Full Text Threshold (Characters/Tokens) | | | Leave modest; small notes can inline |
| Hybrid Search | `ENABLE_RAG_HYBRID_SEARCH` | False | **On** |
| Reranking Engine | `RAG_RERANKING_ENGINE` | empty = local ST | **Default (SentenceTransformers)** |
| Reranking Model | `RAG_RERANKING_MODEL` | empty | **`ibm-granite/granite-embedding-reranker-english-r2`** |
| Top K | `RAG_TOP_K` | **10** | **20–50** with hybrid |
| Top K Reranker | `RAG_TOP_K_RERANKER` | **10** | **5** (what actually enters the 16k window) |
| Minimum Score / Relevance Threshold | `RAG_RELEVANCE_THRESHOLD` | 0.0 | **0.0** until you have a labeled set. This threshold **also filters Memory Context hits**. |
| BM25 Weight | `HYBRID_BM25_WEIGHT` / `RAG_HYBRID_BM25_WEIGHT` | 0.5 | 0.5 |
| RAG Template | | built-in | Keep `{{CONTEXT}}`. Do **not** add `{{QUERY}}` (query is appended; placeholder duplicates it). |

**Pitfalls [sourced from OWUI docs]**

- Reranker must be a **Hugging Face id or local path**. An Ollama tag will not load. On load failure, OWUI **turns Hybrid Search off** and logs `Error loading reranking model:`.
- Hybrid errors fall back to vector search; the message is DEBUG-only (`Hybrid search failed, falling back to vector search:`). Set `GLOBAL_LOG_LEVEL=DEBUG` once after enabling hybrid.
- Changing chunk size/overlap requires **reindex**.
- Ollama embeddings + `gemma4:26b` on one GPU: the embed model is tiny, but a cold load still evicts. `OLLAMA_MAX_LOADED_MODELS=2` and `OLLAMA_KEEP_ALIVE=5m` keeps both resident while you chat, then frees RAM; nomic is ~274 MB — they should.

### Full Context vs Knowledge vs Native tools

- **Focused Retrieval** (default): inject Top K (or Top K Reranker) chunks.
- **Full text** per attached KB/file: dump the whole file into the prompt. Fine for a style guide; fatal for a book at 16k.
- **Always Use Full Text**: every document. Leave off.
- Files under the Full Text Threshold are inlined even when Full text is off.
- **Native function calling is the default.** A knowledge base attached to the **model** is **not** auto-injected; the model must call `query_knowledge_files` / `view_file`. If “the KB does nothing,” this is why ([Knowledge docs](https://docs.openwebui.com/features/workspace/knowledge), troubleshooting item 13).
- `ENABLE_KB_EXEC` (shell-like `ls`/`grep`/`cat` over KBs) is **off by default**, experimental, Native-only. Leave off for Gemma 4 26B until Q4 measures tool reliability.

### Memory

| Control | Where | Default | Notes |
| --- | --- | --- | --- |
| Memories (global) | Settings → General → Features; `ENABLE_MEMORIES` | True | |
| Personal Memory switch | **Settings → Personalization → Memory** | | Tutorial already recommends on. Sovereign pipe also injects up to `MAX_MEMORY_CHARS=2000` from the DB. |
| Memory System Context | Settings → General → Features; `ENABLE_MEMORY_SYSTEM_CONTEXT` | True | Injects memories into the prompt. Native: hidden `recall_memories` tool result. |
| User vs Context types | Add Memory dialog | | **User** = always in prompt (cap `MEMORIES_USER_CHAR_LIMIT=2000`). **Context** = vector + path match on last **seven** messages (cap 2000). |
| Memory tools | Model editor → Features / Builtin Tools → Memory | on | `add_memory`, `search_memories`, … Native only. |
| Background review | `ENABLE_MEMORY_BACKGROUND_REVIEW` | **off** | Extra LLM passes every N turns. Leave off on 16GB. |

OWUI’s own warning: **“Frontier models manage memory well; small local models may store or retrieve information inconsistently.”** Gemma 4 26B is above their “very small” band but below the models they name as the floor for autonomous memory. Prefer **manual User memories** for durable facts; treat autonomous `add_memory` as best-effort.

### Web search

Web pages are 4k–8k+ tokens after extraction. At Ollama’s 4k default, **retrieved pages are truncated or unused** (OWUI RAG page warning). 16k is the minimum that makes `#https://…` and DuckDuckGo-in-the-pipe useful. Still: search snippets + RAG, not “paste the whole SERP.”

### Context Compaction (Settings → Interface, admin)

`ENABLE_CONTEXT_COMPACTION` default **off**. Global threshold default **80,000** tokens (`CONTEXT_COMPACTION_TOKEN_THRESHOLD`) — **above this machine’s window**, so it would never fire. If you enable it:

- Threshold **12000** for Gemma 4 26B (leave ~4k for system, tools, RAG, reply).
- Retained Messages **40%** (default; clamped 10–50).
- Compaction model: **Current Model** or Bolt to save VRAM **[estimate]**.
- Compaction summarizes history only; system prompt, tools, RAG, web, memory are rebuilt every turn [sourced].
- It can **decline to split** if it cannot cut on a user message — not a hard cap. For a hard cap, use a filter (the Sovereign pipe already trims to `MAX_HISTORY_CHARS=48000` ≈ 12k tokens).

---

## 6. Memory systems beyond Open WebUI

### Benchmarks, with the inflation problem

**LoCoMo** (Maharana et al. 2024): multi-session conversational QA (single-hop, multi-hop, temporal, open-domain). Headline vendor numbers in 2025–2026 range from ~67% to 94% depending on **judge model, prompt, category 5 (adversarial) inclusion, and top-k**. Independent audits:

- Mem0 paper ([arXiv:2504.19413](https://arxiv.org/abs/2504.19413)): Mem0 66.9 LLM-as-judge, Mem0-graph 68.4, Zep 66, best RAG 61, **full-context baseline 72.9**. Mem0 is **worse than stuffing the transcript** and **better on p95 latency (−91%) and token cost (−90% vs full context)** [sourced].
- Zep originally published ~84%; Mem0 CTO showed category-5 numerator/denominator mismatch; Zep later posted **75.14% ± 0.17** [sourced: getzep/zep-papers#5].
- Community re-runs of Mem0’s platform script have printed ~20% when timestamps were overwritten with “now” [sourced: mem0#3944].
- Gemini 2.5 Flash with **no memory system** has been reported ~73% on LoCoMo — in the same band as dedicated memory products [sourced: field reports].

**LongMemEval** (Wu et al., [arXiv:2410.10813](https://arxiv.org/abs/2410.10813)): 500 questions, five skills (IE, multi-session, temporal, knowledge update, abstention). LongMemEval-S ~115k tokens, -M ~1.5M. Long-context LLMs drop **30–60%** from a focused prompt to the full history; commercial models **30–70%** even on the simpler setting [sourced]. Their ablations (round-level keys **+9.4 recall@k / +5.4 QA**, time-aware expansion **+6.8–11.3 temporal recall**, structured answers **+10 QA even with perfect retrieval**) matter more than switching vendors [sourced].

**A-MEM** (Xu et al., NeurIPS 2025, [arXiv:2502.12110](https://arxiv.org/abs/2502.12110)): Zettelkasten-style notes + LLM link/evolve. On LoCoMo with GPT-4o-mini, multi-hop F1 **27.02 vs ReadAgent 9.15**, tokens **2,520 vs ~16,910**. They ran Qwen 1.5B/3B and Llama 3.2 1B/3B **via Ollama**. Gains shrink on tiny models; JSON tool discipline is the failure mode [sourced].

**Letta / MemGPT**: OS-style paging. Letta’s own LoCoMo blog (filesystem agent) **74%** — next to the full-context 72.9% line. Local Letta+Ollama is a second service, second prompt budget, and needs a model that writes valid tool JSON. **Not worth it until OWUI Memory is exhausted.**

**Zep / Graphiti**: temporal knowledge graph. Docs note **Ollama JSON formatting failures** on Llama 3.1 8B. Graph extraction on Gemma 4 26B will be slow and lossy **[estimate]**.

**Honest expected gain on this PC**

| Move | Accuracy vs “just the 16k window” | Cost | Tag |
| --- | --- | --- | --- |
| OWUI Memory, manual User facts | Stops preference amnesia | ~2k chars/turn | sourced mechanism; gain is qualitative |
| OWUI Memory autonomous tools | Spotty on small local models | extra tool round | sourced OWUI warning |
| Mem0/A-MEM/Zep/Letta | Vendor +5–20 LoCoMo points vs RAG; **often ≤ full-context** | extra process, extra LLM calls per turn | sourced papers + audits |
| Long Document map/merge | Only way to cover a book | minutes, not milliseconds | in-repo design |

**Recommendation:** turn Memory on, write a dozen User facts yourself, keep Context memories for projects, do not install Mem0. Revisit A-MEM only if you want a research side project; it is the only one with a documented Ollama path and a real multi-hop gain in a paper.

---

## 7. Compression, prompt cache, KV offload

### Context compression / summarization

- **OWUI Context Compaction** — see §5. Threshold must be **&lt; num_ctx**.
- **Sovereign pipe** already trims history to ~12k tokens of text (`MAX_HISTORY_CHARS=48000`) and memories to 2k chars. That is the working compressor.
- **Long Document pass-1** (Bolt per-chunk summary → global summary) is the right compressor for PDFs. Li et al. 2025 found summarization-based retrieval ≈ LC on QA [sourced].
- Do not add LLMLingua/LongLLMLingua unless compaction is measured and still overflowing; they need a GPU token-classifier and fight the main model for VRAM **[estimate]**.

### Prompt cache (llama.cpp / Ollama)

llama.cpp **host-memory prompt cache** (PR [#16391](https://github.com/ggml-org/llama.cpp/pull/16391), Oct 2025): `--cache-ram N` MiB (`-cram`), default pool **8192 MiB** in current Ollama builds. Prefix reuse skips prompt prefill. llama.cpp tutorial numbers: TTFT 4.3s → **0.3s (93%)** on a cache hit [sourced, one setup]. Ollama enables this by default; **the size is not configurable** in Ollama (issue [#18072](https://github.com/ollama/ollama/issues/18072) closed as duplicate of a “already implemented” request — verify in your Ollama version’s load log: `prompt cache is enabled, size limit: 8192 MiB`).

**What this does for you:** repeated RAG template + system prompt + Memory block should prefill fast on turn 2+ of the same chat. **It does not enlarge context.** A new chat or a changed prefix (different retrieved chunks) misses.

OWUI compaction notes that if the **chat model** writes the summary, a cache-aware provider can reuse the history prefix [sourced].

### KV offload

- llama.cpp: `--no-kv-offload` keeps KV on CPU/RAM; `--cache-type-k/v q8_0`; `--cache-ram` is the **prompt** cache, not the live KV.
- Community reports **30–50% tok/s loss** when KV lives in DDR5 vs VRAM [estimate range, multiple blogs].
- Ollama has **no** first-class “put KV in RAM, keep weights on GPU” knob. If KV does not fit, Ollama **partially offloads layers** (weights+KV), which is worse than llama.cpp `--no-kv-offload`.
- **Do not** chase 64k on Gemma 4 26B via offload. Use RAG / the Long Document pipe.

Keep `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` — that is the VRAM win that is already on (~2× KV compression vs fp16, **[sourced formula]**). `q4_0` KV is another ~2×; quality cost on global layers is **not** published for Gemma 4. Skip until 16k q8_0 is tight.

---

## 8. Concrete settings (copy-paste)

### Ollama (already in the tutorial — keep)

```powershell
[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH','16384','User')
[Environment]::SetEnvironmentVariable('OLLAMA_MAX_LOADED_MODELS','2','User')
[Environment]::SetEnvironmentVariable('OLLAMA_KEEP_ALIVE','5m','User')
[Environment]::SetEnvironmentVariable('OLLAMA_FLASH_ATTENTION','1','User')
[Environment]::SetEnvironmentVariable('OLLAMA_KV_CACHE_TYPE','q8_0','User')
[Environment]::SetEnvironmentVariable('OLLAMA_NUM_PARALLEL','1','User')
```

Then `ollama pull nomic-embed-text`. After restart: `ollama ps` while a Gemma chat is running — expect `CONTEXT 16384` and `PROCESSOR` 100% GPU or a small CPU fraction on Q4_K_M.

### Open WebUI Documents

- Extraction: **docling**
- Splitter: **token**, markdown headers **on**, size **768**, overlap **96**, min-size target **384**
- Embed engine: **Ollama** / `nomic-embed-text` + Nomic prefixes
- Hybrid **on**; rerank ST / `ibm-granite/granite-embedding-reranker-english-r2`
- Top K **30**, Top K Reranker **5**, threshold **0.0**
- Full Context **off**
- Reindex Knowledge after the change

### Open WebUI model editor (`gemma4:26b` and the Sovereign pipe’s underlying model)

- Advanced Params → Context Length **16384**
- Native function calling: leave default unless Q4 says otherwise
- Memory capability **on**; Knowledge Base tools **on** if you use Workspace Knowledge
- Context Compaction: enable globally, threshold **12000**, or rely on the pipe’s 48k-char trim

### Personalization

- Memory **on**
- Add User memories for standing preferences (name, tone, “never use cloud APIs”, hardware)
- Project facts as Context memories with a path (`writing/novel`)

### Expected gains on *this* hardware

| Change | Retrieval / QA | VRAM / speed | Tag |
| --- | --- | --- | --- |
| 4k → 16k context | Web search and RAG chunks actually fit | +~0.26–0.52 GB KV q8_0 on Gemma 26B | sourced (OWUI warning) + calc |
| Hybrid + Granite rerank vs MiniLM vector | Fewer missed names/part-numbers; cleaner top-5 | +~0.6 GB at rerank time | Anthropic 49–67% failure drop is **their** stack; **[estimate] 10–25% fewer wrong-chunk answers** here |
| Nomic vs MiniLM | Better English retrieval at 8k chunk budget | ~274 MB, stays loaded | Nomic MTEB 62.3 vs MiniLM ~56 **[sourced MTEB, different eval years]** |
| Contextual heading prefixes | Better BM25 hit rate | Bolt-time at ingest if generated | Anthropic 35%; **[estimate] 10–20%** with headings only |
| Long Document pipe vs RAG for glossaries | Completeness (every section visited) | minutes | in-repo; Li 2025 summarization ≈ LC |
| Memory User facts | Cross-chat preferences | 2k chars | qualitative |
| Mem0/Letta | Unlikely to beat 16k transcript + Memory | extra service | sourced LoCoMo full-context ≥ Mem0 |
| 16k → 32k on Gemma 26B | Marginal NoLiMa-style gain | risk of CPU spill | **[estimate] skip** until `ollama ps` is 100% GPU at 16k |
| Compaction @12k | Long chats keep going | one summary call | sourced mechanism |

---

## 9. Top ranked actions for Q3

1. **Prove you are not on 4k.** `ollama ps` during a chat must show `CONTEXT 16384`. Set the same number in **Settings → Models → Advanced Params**. This is the highest-leverage fix OWUI documents for RAG and web search.

2. **Install `nomic-embed-text` and point Documents at Ollama + Nomic prefixes.** Replace MiniLM. Reindex.

3. **Turn Hybrid Search on with IBM Granite reranker v2 English** (`ibm-granite/granite-embedding-reranker-english-r2`). Top K 30 / rerank 5 / threshold 0. Do **not** use the BGE id in OWUI’s examples.

4. **Leave Full Context off.** Use the Long Document pipe for whole-PDF jobs; use RAG for “find the paragraph about X.”

5. **Turn Memory on and write User facts by hand.** Do not expect Gemma 4 26B to maintain a clean memory bank via tools. Keep `RAG_RELEVANCE_THRESHOLD=0` so Context memories are not silently dropped.

6. **If long chats die, enable Context Compaction at 12k** (or keep the Sovereign 48k-char trim, which already does this). Do not use the 80k default.

7. **Optional experiment:** QAT `gemma4:26b` + 32k context, `NUM_PARALLEL=1`, watch `ollama ps`. Keep 16k if GPU% drops.

8. **Do not install Mem0, Zep, Letta, or A-MEM** until 1–6 are done. Full-context and simple RAG beat or tie them on LoCoMo once you discount vendor judges; they also need a stronger tool-calling model than this box should spend VRAM on.

9. **Do not wait for Docling HybridChunker in OWUI.** Markdown-header split + token chunks + heading-enriched hybrid is the available 80%. Revisit when #25141 ships.

10. **Never raise `OLLAMA_NUM_PARALLEL` to feed RAG.** It doubles KV reservation and cut throughput ~45% in the tutorial’s own measurement.

---

## Sources (primary)

- Ollama context length: https://docs.ollama.com/context-length
- Open WebUI: RAG, Knowledge, Memory, env-configuration, context-window, troubleshooting/rag (docs.openwebui.com, fetched Dec 2026)
- Gemma 4 model card: https://gemma.ai/models/gemma-4/model-card.md ; K=V serving gap: arXiv:2611.23035
- RULER: Hsieh et al., arXiv:2404.06654
- NoLiMa: Modarressi et al., arXiv:2502.05167
- Lost in the Middle: Liu et al., arXiv:2307.03172
- LongBench v2: Bai et al., arXiv:2412.15204
- Context Rot: Hong, Troynikov, Huber, Chroma, July 2025
- RAG vs LC + Self-Route: Li et al., arXiv:2407.16833
- LC vs RAG revisit: Li et al., arXiv:2501.01880
- Anthropic Contextual Retrieval, Sep 2024
- LongMemEval: Wu et al., arXiv:2410.10813
- Mem0: Chhikara et al., arXiv:2504.19413; LoCoMo audits: getzep/zep-papers#5, locomo-audit
- A-MEM: Xu et al., arXiv:2502.12110
- Docling HybridChunker: docling-project.github.io/docling/concepts/chunking ; OWUI discussion #25141
- llama.cpp host prompt cache: ggml-org/llama.cpp#16391 ; Ollama cache size: ollama/ollama#18072
- Model cards: nomic-embed-text-v1.5; granite-embedding-reranker-english-r2; mxbai-rerank-*-v2 (qwen2); snowflake-arctic-embed-l-v2.0 (bge-m3-retromae); llama-nemotron-embed/rerank-1b-v2 (OpenMDW-1.1); jina-reranker-v2 (CC-BY-NC); embeddinggemma-300m (Gemma ToU)
- In-repo: `docs/TUTORIAL.md`, `lib/glossary_engine.py` (`CHUNK_WORDS=3500`), `lib/chat_history.py` (`MAX_HISTORY_CHARS=48000`, `MAX_MEMORY_CHARS=2000`)
