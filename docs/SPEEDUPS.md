# Speedups (research of 5 Dec 2026): what changed and how to deploy

Branch `speedups`. Source research: `speedup_research.md`, `docs/Q3-long-context-memory.md`.
US/allied models only; nothing Chinese-derived, nothing abliterated.

## Code changes (run on the PC after `InstallCode`)
| # | Change | Files |
|---|---|---|
| 1 | Router: rules -> CPU kNN on `all-MiniLM-L6-v2` (threshold 0.55, 0.62 for agent/image/web) -> default `chat`. Bolt classifies only if already loaded (`/api/ps`). Falls back to the old Bolt router if the encoder cannot load. The pipe dispatches on the computed route (quick = Gemma with no tools). | `lib/intent_router.py`, `lib/route_knn.py`, `lib/router_examples.jsonl`, `lib/sovereign_pipe.py` |
| 4 | Agent loop: identical failed call is never re-run; failures come back as an abstract error with no arguments; third identical successful call is blocked; 3 blocks force a tool-free final answer; per-route tool subsets (4-7 tools); tool results older than the last 2 are masked. `MAX_STEPS` stays 16. Result reports `hit_cap`, `repeated_calls`, `failed_calls`. | `lib/sovereign_agent.py` |
| - | One model config: `lib/sovereign_models.py`, overridden by `open-webui-data\lib\sovereign_models.json` (written by the deploy). Delete the JSON to go back to defaults. | all 6 former hardcoded files |
| 6/7 | Optional llama-server backend (OpenAI API, started on demand, Ollama unloaded first, stopped after the job when `unload_after_job`). | `lib/llm_backend.py` |

Pipe valves changed: `AGENT_MODEL` -> `AGENT_MODEL_OVERRIDE` (empty = per-route config), Long Document `FAST_MODEL/MAIN_MODEL` -> `*_OVERRIDE`. Old saved valve values are ignored.

## Deploy order (PC online, from the repo clone on branch `speedups`)
```powershell
git fetch; git checkout speedups
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\speedups\Invoke-SovereignSpeedups.ps1
```
`-Step All` runs, in order: Preflight, Backup, Baseline, InstallCode, PullQat, Context, KvAB, Rag, Router, ABModels, After.
Human steps (the script pauses unless `-NonInteractive`):
1. Preflight: if Ollama < 0.40.21, tray icon > "Restart to update".
2. Rag: Admin > Settings > Documents > check values > "Reindex Knowledge Base Vectors".
3. Router: label `Documents\Sovereign AI\speedups\router\labels.jsonl` (200-400 turns), then `-Step Router` again.

Opt-in afterwards:
```powershell
...\Invoke-SovereignSpeedups.ps1 -Step LlamaCpp
...\Invoke-SovereignSpeedups.ps1 -Step Lightning          # tune --n-cpu-moe; add -Enable to route agent jobs to it
...\Invoke-SovereignSpeedups.ps1 -Step Mtp                # QAT GGUF + MTP vs Ollama; add -Enable if it wins
...\Invoke-SovereignSpeedups.ps1 -Step After              # before/after table incl. the MTP row
```
Rollback: `.\scripts\windows\speedups\Rollback-SovereignSpeedups.ps1` (`-Only Config|Env|Lib|Launchers|Db`, `-RemoveDownloads`).

## Downloads
| Item | Size | Step |
|---|---|---|
| gemma4:26b-a4b-it-qat (Ollama) | ~16 GB | PullQat |
| nomic-embed-text (Ollama) | ~0.27 GB | PullQat / Rag |
| Granite reranker r2 (HF, by Open WebUI) | ~0.6 GB | first RAG query |
| all-MiniLM-L6-v2 (HF) | ~0.09 GB (often already cached by Open WebUI) | first routed turn |
| muse-glimmer + gpt-oss:20b (Ollama) | ~18 + ~14 GB | ABModels (`-SkipCandidates` to skip) |
| llama.cpp CUDA 13.x build + cudart | ~0.24 + ~0.43 GB | LlamaCpp |
| Lightning GGUF (only if Ollama's blob will not load) | ~18.9 GB | Lightning |
| Gemma QAT GGUF + mmproj + MTP Q8_0 | 14.44 + 1.19 + 0.46 GB | Mtp |
| uv env with sentence-transformers for router eval | a few hundred MB | Router |

Outputs: `Documents\Sovereign AI\speedups\` (bench, ab, router, llama, backups, `before-after.md`, `speedups.log`). Models: `%LOCALAPPDATA%\AIStack\models`, `%LOCALAPPDATA%\AIStack\llama.cpp`.

## Install without benchmarking (`-SetupOnly`)

When the GPU is busy (MATLAB, ComfyUI, games), install the opt-in pieces without timing anything:

    .\scripts\windows\speedups\Invoke-SovereignSpeedups.ps1 -Step ABModels  -SetupOnly   # pulls muse-glimmer, gpt-oss:20b
    .\scripts\windows\speedups\Invoke-SovereignSpeedups.ps1 -Step LlamaCpp
    .\scripts\windows\speedups\Invoke-SovereignSpeedups.ps1 -Step Lightning -SetupOnly   # load check + untuned profile
    .\scripts\windows\speedups\Invoke-SovereignSpeedups.ps1 -Step Mtp       -SetupOnly   # downloads + untuned profile

Profiles written this way carry `"provisional": true` and are never enabled. Later, on a quiet GPU, run
`-Step KvAB`, `-Step ABModels`, `-Step Lightning`, `-Step Mtp`, then `-Step After`, and add `-Enable` to
Lightning or Mtp only if it wins.
