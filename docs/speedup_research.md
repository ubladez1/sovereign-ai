# Sovereign AI: faster and better on the RTX 5080 (research, 5 Dec 2026)

Setup: Windows 11, Core Ultra 9 285K, 32 GB DDR5 (from memory), RTX 5080 16 GB. Ollama 0.40.17, Open WebUI 0.13.5, custom auto-router pipe, gemma4:26b, nemotron-3.5-lightning, nemotron-3.5-bolt:e4b (router).
Hard rule applied: US/allied models only, no Chinese models or derivatives, no abliterated models. Lineage (base model) was checked; training-data provenance (synthetic data made by other open models) was NOT audited.
Method: five parallel Grok CLI research runs (one per question) plus direct spot-checks (marked "opened" below). Anything not marked "opened" comes from those runs and was not re-opened by me.

## Spot-checked directly (opened this session)
- Ollama releases (GitHub API): v0.40.17 = 2026-11-10; v0.40.21 = 2026-12-04 is latest stable; v0.40.22-rc0 prerelease 2026-12-05.
- ollama.com/library/gemma4/tags: gemma4:26b = 16-19 GB; gemma4:26b-a4b-it-qat = 16 GB; gemma4:26b-a4b-it-q4_K_M = 18 GB; gemma4:26b-a4b-it-mtp-q4_K_M = 19 GB; gemma4:12b-it-qat = 7.2 GB.
- docs.ollama.com/faq: default context 4096; OLLAMA_KV_CACHE_TYPE f16/q8_0/q4_0 (q8_0 ~1/2 memory "very small loss", q4_0 ~1/4 "small-medium loss"); needs flash attention.
- HF google/gemma-4-26B-A4B-it-qat-q4_0-gguf: Apache-2.0; gemma-4-26B_q4_0-it.gguf = 14.44 GB, plus a separate vision mmproj of 1.19 GB.
- HF google/gemma-4-26B-A4B-it-assistant exists (official MTP drafter). llama.cpp PR #23398 "llama : add Gemma4 MTP" merged 2026-06-07.
- Ollama issue #11772 (MoE expert offload flag) still open; #18944 (tool calls fail when format=json) still open.
- HF ibm-granite/granite-embedding-reranker-english-r2: Apache-2.0. Ollama nomic-embed-text exists.
- HF Meta-muse/Muse-Glimmer-30B: Apache-2.0; ollama.com/library/muse-glimmer lists latest = 18 GB, text+image, 128K.
- Ollama tags: nemotron-3.5-lightning 19-25 GB, 1M ctx, text only; nemotron-3.5-bolt:e4b 7.2-7.9 GB text+image; gpt-oss latest 14 GB text; granite4.2 8B 5.3 GB / 30B 18 GB text; ministral-3:14b 9.1 GB text+image.
- arXiv IDs exist with matching titles: 2603.04445, 2606.07587, 2605.06350, 2601.07206 (routing), 2607.28576, 2608.23651 (agents), 2611.25813 (Gemma MTP), 2607.02770 (Gemma 4 report), 2408.02442.

## Top 10 actions (ranked)
| # | Action | Gain | Effort | Source |
|---|---|---|---|---|
| 1 | Stop calling Bolt on text turns: rules, then CPU embedding kNN (MiniLM, 80 MB), default `chat`; dispatch on the route you compute. Bolt only for vision. | ESTIMATE 5-15 s saved on every missed-rule turn (no Gemma reload). Bolt (7.9 GB) cannot sit next to a 16 GB Gemma, so OLLAMA_MAX_LOADED_MODELS=2 does not prevent eviction. | Med, 2-3 h plus 20 min labeling | LLMRouterBench arXiv:2601.07206; Routing Plateau arXiv:2606.07587; Ollama FAQ |
| 2 | Pull Gemma QAT: `ollama pull gemma4:26b-a4b-it-qat` (16 GB), confirm `ollama ps` shows 100% GPU. | Removes CPU spill. Third-party (not opened): ~117 t/s llama.cpp on a 5080 vs ~84 t/s with 26% spill. ESTIMATE for Ollama. | Low, 15 min | ollama.com/library/gemma4/tags (opened); llm-bench.io, vram16 (not opened) |
| 3 | Update Ollama 0.40.17 to 0.40.21 (tray, Restart to update). | THIN: bundled llama.cpp is newer (b12973); no measured gain. | Low, 5 min | github.com/ollama/ollama/releases (opened) |
| 4 | Agent loop: detect repeated failed calls, return an abstract error (not the failed args), per-route tool subsets (11 to 4-7), mask old observations. Do not raise MAX_STEPS 16 first. | Sourced mechanism: appending a failed call raises repeat probability 0.06 to 0.54 in small models; replacing it cuts exact repeats to 0 (135M-1.7B models, not Gemma 26B). Tool retrieval analog: 13.6% to 43.1% (RAG-MCP). | Med, 2-4 h | arXiv:2608.23651 (opened); RAG-MCP |
| 5 | RAG settings: Hybrid on, `nomic-embed-text` via Ollama, IBM Granite reranker r2, Top K 30, rerank 5, chunk 768/96. Avoid BGE, Qwen, mxbai v2, Arctic v2 (Chinese-derived). | Anthropic contextual retrieval: 35% / 49% / 67% fewer failed top-20 retrievals (embed / +BM25 / +rerank, their corpora). ESTIMATE 10-25% here. | Low-med, 1 h plus reindex | anthropic.com/news/contextual-retrieval; HF granite reranker (opened) |
| 6 | Lightning on 16 GB: use llama-server expert offload (`--n-cpu-moe`, `-ngl 999`), keep it unloaded between agent jobs. Ollama has no equivalent. | THIN: one community report on a 5080, 35B MoE: 14.6 to 36.5 t/s. Method known to be lossless. | Med, 1-2 h | llama.cpp server README; Ollama #11772 (opened) |
| 7 | Gemma MTP drafter in llama-server (`-md ... --spec-type draft-mtp --spec-draft-n-max 2`), only with a model that is fully on GPU (QAT 14.4 GB or Unsloth IQ4_NL 13.6 GB). | Official: 1.34x for the 26B MoE at batch 1 (H100, bf16), 3.14x for dense 31B. Expect 1.3-1.8x ESTIMATE. | Med, 1-2 h | arXiv:2611.25813; llama.cpp PR #23398 (opened) |
| 8 | Check context really is 16384 (`ollama ps` CONTEXT column) in both OLLAMA_CONTEXT_LENGTH and the Open WebUI model's Advanced Params. | Correctness: at 4096 RAG chunks are silently dropped. | Low, 5 min | docs.ollama.com/faq (opened) |
| 9 | A/B KV cache: keep flash attention + q8_0; revert to f16 if tok/s collapses; never q4_0 globally. | Small VRAM saving on Gemma 4 (hybrid attention already cheap: +0.28 GB at 32K). | Low, 20 min | Ollama FAQ (opened); Gemma 4 report arXiv:2607.02770 |
| 10 | Test `muse-glimmer` (Meta, 18 GB) and `gpt-oss:20b` (14 GB) on your own vision/agent prompts. | Vendor tables only, see Q5. Glimmer is the only candidate with evidence of beating Gemma 4 31B on agent rows. | Low, 30 min each | HF Meta-muse/Muse-Glimmer-30B (opened) |

## Q1. Faster inference on 16 GB
- Ollama 0.40.17 is real but five patches old. Gemma 4 26B is a 25.2B-parameter MoE with 3.8B active (HF card). Lightning is a ~30B hybrid Mamba-2 + MoE (3B active, 6 attention layers).
- Quant formats that fit: Google QAT Q4_0 14.4 GB (+1.19 GB mmproj for vision), Unsloth UD-IQ4_NL / IQ4_XS 13.6 GB, UD-Q3_K_XL 12.9 GB. Q4_K_M (16.9-18 GB) spills. The Ollama default `gemma4:26b` is 16-19 GB, so it may spill on 16 GB.
- Speculative decoding: official Gemma 4 MTP drafters exist (26B drafter ~430M params). Works in llama.cpp (`--spec-type draft-mtp`) and vLLM. Ollama has no automatic MTP on NVIDIA GGUFs (automatic on Apple MLX only); the `-mtp-q4_K_M` Ollama tag is 19 GB and does not fit. MoE caveat: verifying drafts can activate extra experts, so the gain is small at batch 1 (1.34x). EAGLE-3 / Medusa: no first-party 26B head. n-gram (`--spec-type ngram-mod`): free, helps rewrite/repeat jobs such as the Long Document pipe.
- KV cache: Ollama `OLLAMA_KV_CACHE_TYPE` is global and needs flash attention. Gemma 4 uses head dims 256/512 which historically missed CUDA flash-attn kernels (if tok/s drops after q8_0, revert). One report measures Gemma 4 26B q8_0 KV as more sensitive (KL 0.377) than Qwen (0.04). THIN: single source.
- NVFP4/MXFP4 on Blackwell: llama.cpp on Windows supports them; decode is about the same as Q4, prefill up to ~45% faster in one report. Ollama NVFP4 tags are MLX (Apple). vLLM native Windows has no Blackwell FP4; WSL2 does.
- MoE offload: llama.cpp `--cpu-moe` / `--n-cpu-moe N` / `-ot "exps=CPU"`; keep `-ngl` high. Setting `num_gpu` in Ollama disables its automatic placement.
- Ollama knobs: OLLAMA_NUM_PARALLEL=1 (your tutorial measured 90 to 50 t/s at 2), flash attention on, keep_alive long for the daily model, short for Lightning.
- Other runtimes: when the model fits, Ollama, LM Studio and llama.cpp are within a few percent in one Nov 2026 test. A different report (llama.cpp issue #28196, not opened) puts Windows Ollama ~1.5x behind Linux llama.cpp on an RTX 5090. CONFLICTING: measure on your box. vLLM/SGLang win concurrency (936 vs 74 t/s at 32 streams on a 5090), not single-user 16 GB. TensorRT-LLM native Windows is deprecated. LM Studio's Gemma 4 MTP is broken on RTX 50 (issues #2153, #2244).

## Q2. Routing
- Your pipe already does rules first, then Bolt one-word classification, but only `quick` short-circuits; everything else goes to the Gemma agent loop (so ROUTE_MODELS is unused). On 16 GB a Bolt call evicts Gemma and the answer reloads it.
- Literature: RouteLLM (95% of GPT-4 quality at 26% GPT-4 calls on MT-Bench), RouterBench, FrugalGPT, Hybrid LLM (up to 40% fewer large calls) are cloud cost routers. LLMRouterBench (arXiv:2601.07206): many routers fail a simple baseline; embedding backbone barely matters. Routing Plateau (arXiv:2606.07587): kNN sits in the same band as fancy routers. Is Escalation Worth It (arXiv:2605.06350): two-model cascade helps, depth beyond 2 rarely.
- Origin filter: Arch-Router 1.5B and NVIDIA's Qwen-1.7B router are Qwen-based, excluded. Do not use BAAI/bge-small as the encoder. Use all-MiniLM-L6-v2 (CPU, ~80 MB, ~8 ms per passage per a vendor source) or nomic-embed-text.
- Cascade: image/files/web regex (facts, not guesses) -> CPU kNN with a confidence threshold -> default `chat` (or Bolt only if already loaded per `/api/ps`). Constrained label: Ollama `format` enum or one-token with logprobs threshold.
- Eval: export webui.db chats, hand-label 200-400 turns, split by conversation, compare rules / rules+kNN / rules+Bolt; success = Gemma never unloads on a chat turn.
- ESTIMATE only: kNN reaches 85-95% of Bolt's intent accuracy after ~200 labels.

## Q3. Long context and memory
- Advertised 128K-1M windows are not usable on 16 GB. NoLiMa: 11 of 13 models claiming >=128K fell below half of their short-context score at 32K. RULER, LongBench v2 agree. Self-Route (EMNLP 2024): long context beats RAG by 3.6-13.1 points when the doc fits; a routing hybrid cut cost 39-65%.
- Gemma 4 26B KV (llama.cpp stores full K and V): ~0.5 GiB at 16K, ~0.84 GiB at 32K (fp16), about half with q8_0, plus 0.5-1.5 GiB buffers (ESTIMATE). QAT weights are 14.4 GB, so 16K is the practical default; 32K only with QAT.
- Embedding/reranker origin audit: avoid BAAI bge-*, Qwen embed/rerank, Mixedbread mxbai-rerank-v2 (Qwen2 base), Snowflake arctic-embed v2 (BGE-M3 base). Use nomic-embed-text (US, Apache 2.0) and ibm-granite/granite-embedding-reranker-english-r2 (Apache 2.0). Jina rerankers are CC-BY-NC.
- Open WebUI 0.13.x (Settings > Documents): engine docling, token splitter, chunk 768, overlap 96, Ollama embeddings, Hybrid Search on, Top K 30, rerank Top K 5, Full Context off; reranker must be a Hugging Face id. Docling HybridChunker is not wired into Open WebUI. Context compaction defaults to 80K, which never fires on this GPU; use ~12K if enabled.
- Memory: Open WebUI Memory is fine; write User facts by hand. Mem0 reports full-context 72.9% vs Mem0 66.9% on LoCoMo (its own table); Mem0/Letta/Zep win on latency, not accuracy. Skip for now.

## Q4. Agent reliability
- Your loop: 16 steps (`MAX_STEPS`), 11 tools always in the prompt, 12,000-char observation cap, think off, temp 0.2, no structured format, no loop detector, FALLBACK_AGENT_MODEL defined but unused.
- Keep `think:false` and no `format` on tool turns (Ollama #18944 open: tool calls fail with format=json). Use `format` with a schema only in a separate tool-free call (temp 0, schema in prompt). Format restriction can hurt reasoning (arXiv:2408.02442).
- Native tools: gemma4:26b, lightning, bolt all support tools in Ollama. Your Sovereign pipe runs its own loop, so Open WebUI's Native mode does not apply; Native only matters for MCP via mcpo (use a function-name filter, a 90-tool catalog gave blank replies).
- Reflection: on 1.5-7B models equal-cost repeated sampling beat Reflexion/Self-Refine (arXiv:2607.28576); verification works where a tool gives ground truth (your check_glossary). Self-consistency N-sampling is impractical on 16 GB.
- Eval: Gemma 4 Tau2 averages (Google, thinking on): 31B 76.9, 12B 69.0, 26B 68.2, E4B 42.2; 26B is weak in telecom (43.0). Do not mix harnesses. Build a 30-task local suite; judge whether 16 steps is too few by cap-hit rate.

## Q5. Models (origin and licence checked)
| Model | Size / fit | Licence | Origin | Verdict |
|---|---|---|---|---|
| gemma4:26b-a4b-it-qat (baseline) | 16 GB tag; 14.4 GB GGUF | Apache 2.0 | Google | Keep as default. MMLU-Pro 82.6, GPQA-D 82.3, LiveCodeBench v6 77.1, Tau2 68.2 (Google) |
| muse-glimmer (30B dense, Meta) | 18 GB; near fit, slower (dense) | Apache 2.0 | Meta (distilled from Muse Spark) | Test first. Meta's table beats Gemma 4 31B on agent rows (MCP Atlas 75.5 vs 54.2, SWE-Pro 51.2 vs 36.9); loses GPQA slightly. Vendor numbers vs 31B, not 26B; card lists 74.9 t/s on a 5090 |
| gpt-oss:20b | 14 GB, fits | Apache 2.0 | OpenAI | Fits fully, native tools, no vision. NVIDIA's same-table: GPQA-D 71.5 vs Gemma 79.6. Control for agent speed, not an upgrade |
| nemotron-3.5-lightning | 19-25 GB; offload | OpenMDW-1.1 | NVIDIA (hybrid Mamba-MoE, not Qwen/Llama) | Mixed vs Gemma 26B on NVIDIA's own table: wins PinchBench 85.4 vs 74.7, BrowseComp 37.0 vs 26.3; loses MMLU-Pro 81.9 vs 85.2, SWE-V 51.6 vs 57.4. Text only |
| nemotron-3.5-bolt:e4b | 7.9 GB | OpenMDW-1.1 + Gemma Apache | Post-trained from Gemma 4 E4B (Google) | OK as router/vision; not a 26B competitor |
| granite4.2:8b / 30b | 5.3 / 18 GB | Apache 2.0 | IBM | 8B for tool-JSON lane only; 30B trails Gemma 26B on GPQA/MMLU-Pro. Text only |
| ministral-3:14b | 9.1 GB, vision | Apache 2.0 | Mistral (France) | Second vision option; below 26B |
| gemma4:12b-it-qat | 7.2 GB | Apache 2.0 | Google | Guaranteed-fit fallback (Tau2 69.0 vs 68.2); weaker MMLU-Pro 77.2 |

Excluded on origin: Deep Cogito 14B/32B (Qwen2.5), 671B (DeepSeek), INTELLECT-2/3 (Qwen/GLM bases), Molmo 2/3 Qwen variants, Arch-Router. Excluded on licence/size: Command A (CC-BY-NC), Mistral Small 4 (119B), Llama 4 Scout, Trinity Mini (GPQA-D 58.6, no library tag), OLMo 3.1 32B, Phi-4 (2025, no vision), LFM2-24B ($10M revenue cap).
Verdict: no US/allied model of the same size or smaller has a clean same-harness win over Gemma 4 26B. Keep it as the default; A/B Muse Glimmer for agent work.

## Thin evidence
- Meta's Glimmer-vs-Gemma numbers are vendor tables against the 31B model, not 26B. No independent RTX 5080 tok/s for candidates.
- MTP gains: official numbers are H100 bf16; GGUF/consumer numbers are vendor or community. Ollama on NVIDIA has no one-click MTP.
- Ollama vs llama.cpp on Windows: reports conflict (within 6% vs ~1.5x). Measure with `eval_count/eval_duration` before and after.
- The 5080 MoE-offload speedup (14.6 to 36.5 t/s) is one report on another model.
- Router accuracy and the 5-15 s saving are estimates until you label your own logs.
- Memory-system vendor LoCoMo numbers do not survive independent reruns (per the research run; not re-verified).
- Tau2/other agent benchmarks are not comparable across Google, NVIDIA and Artificial Analysis harnesses.
- Cloud-router savings (85-98%) are API dollars, not VRAM swaps.
- Training-data provenance of US/allied models was not audited, only base-model lineage.

Source reports from the research runs: /workspace/grok-sov-1..5.txt (raw), /workspace/sov-research/q1.md, q2.md, q5.md, /workspace/sovereign-ai/docs/Q3-long-context-memory.md, and grok-sov-4.txt for Q4.
