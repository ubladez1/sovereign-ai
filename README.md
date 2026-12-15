[![CI](https://github.com/ubladez1/sovereign-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ubladez1/sovereign-ai/actions/workflows/ci.yml)

# Sovereign AI

A private, local assistant stack for a Windows PC with an NVIDIA GPU. Chats, uploads, and generated files stay on the machine. A single Open WebUI assistant (the Sovereign pipe) routes each request to the right local model or tool: short answers, long-document work, web search, file editing, and optional image generation.

This repository is the code that goes with [docs/TUTORIAL.md](docs/TUTORIAL.md). The tutorial is the step-by-step install. The files here are the auto-router, the agent tools, the long-document check-and-fix pipeline, the image hookup, and the Windows launchers.

## What you get

- [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-server` for the default chat model (Gemma 4 26B QAT with an Unsloth MTP drafter), fully on the GPU
- [Ollama](https://ollama.com/) for the fallback chat model, the router, Lightning, and embeddings
- [Open WebUI](https://docs.openwebui.com/) as the chat page, auto-started at logon, listening only on `127.0.0.1`
- [Docling Serve](https://github.com/docling-project/docling-serve) for GPU document reading
- DuckDuckGo web search, used only when a question needs the internet
- Optional phone access through Tailscale Serve (no open firewall ports)
- A chunked long-document pipeline that extracts, summarizes, checks against the source, and writes a versioned fix
- The Sovereign pipe: a general agent with tools, plus a dedicated Long Document pipe with glossary / summary / check / fix modes
- Optional local image generation with [ComfyUI](https://github.com/comfyanonymous/ComfyUI) and FLUX.1 schnell
- Outputs under `%USERPROFILE%\Documents\Sovereign AI`, not on the Desktop
- Optional add-on, **Sovereign AI Bot Mode** ([docs/BOT.md](docs/BOT.md)), off by default: memory, a morning brief, a watched Inbox folder, read-only mail and calendar, Home Assistant control, a sandboxed Python runner, and a jobs inbox. Sends, device actions, and code runs always ask first.

## Models (US and allied sources)

The default models are chosen because they run locally, cover the jobs in this stack, and come from US or allied developers. On the reference PC (an RTX 5080 16 GB), default chat runs on llama.cpp's llama-server, fully on the GPU:

| Role | Model | Source |
| --- | --- | --- |
| Default chat | Gemma 4 26B QAT on llama-server, with the Unsloth MTP drafter (draft n=3, `--no-mmap`). About 216 tok/s on an RTX 5080 16 GB. | Google (United States), Gemma license; Unsloth drafter |
| Fallback chat | Ollama `gemma4:26b-a4b-it-qat`, used when free VRAM is under 15 GB. llama-server is then skipped for 10 minutes. | Google (United States), Gemma license |
| Fast routing, short answers, uploaded images | `nemotron-3.5-bolt:e4b` (kNN router) | NVIDIA (United States) |
| Heavier multi-step plans | `nemotron-3.5-lightning` on Ollama | NVIDIA (United States) |
| RAG embeddings and rerank | `nomic-embed-text` plus the Granite reranker r2 (`ibm-granite/granite-embedding-reranker-english-r2`) | Nomic AI (United States); IBM Granite (United States) |
| Local image generation | FLUX.1 schnell fp8, via ComfyUI | Black Forest Labs (Germany), Apache 2.0, via the official Comfy-Org pack |

KV cache is q8_0, context is 16384, and `keep_alive` is 5m. Measured results and the deploy scripts are in [docs/SPEEDUPS.md](docs/SPEEDUPS.md).

You can substitute other local models, but keep the same roles (a small fast model, a mid-size main model, an optional larger agent model). Prefer official Ollama, llama.cpp, or Hugging Face tags from sources you trust.

This stack does not require any cloud model API.

## Quick start

1. Follow [docs/TUTORIAL.md](docs/TUTORIAL.md) to install Ollama, Open WebUI, Docling Serve, and (optionally) Tailscale and ComfyUI. The launchers and scheduled-task script in `scripts/windows/` match the commands in that guide.

2. Copy the engine into Open WebUI's data directory (from a clone of this repo, in PowerShell):

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\install-lib.ps1
   ```

   Or copy `lib\*.py` and the `comfyui\*.json` workflows into `%USERPROFILE%\open-webui-data\lib` yourself.

3. In Open WebUI, open **Admin > Functions**. Create or update two Pipes by pasting:

   - [`openwebui/functions/sovereign_pipe.py`](openwebui/functions/sovereign_pipe.py)
   - [`openwebui/functions/long_document_pipe.py`](openwebui/functions/long_document_pipe.py)

   Enable both. Then set the default model to **Sovereign** (the tutorial shows how).

4. (Optional) Register the logon tasks after the start scripts are in `%LOCALAPPDATA%\AIStack`:

   ```powershell
   powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\register-scheduled-tasks.ps1
   ```

5. Open `http://127.0.0.1:8080`, start a new chat on Sovereign, and ask it to work with a document, search the web, or (if ComfyUI is running) draw an image.

Environment variables you can set, if you do not want the defaults:

| Variable | Default |
| --- | --- |
| `SOVEREIGN_ROOT` | `%USERPROFILE%\Documents\Sovereign AI` |
| `DATA_DIR` or `OPEN_WEBUI_DATA_DIR` | `%USERPROFILE%\open-webui-data` |
| `AISTACK_DIR` | `%LOCALAPPDATA%\AIStack` |

## Repository layout

```
lib/                      Engine modules used by the pipes (keep these on disk)
openwebui/functions/      Pipe source to import into Open WebUI
scripts/windows/          Start scripts, scheduled-task registration, installers, speedups
comfyui/                  FLUX.1 schnell workflow JSON
config/                   Sovereign AI Bot Mode config template (no secrets)
tests/                    Unit tests (no live models required)
requirements-dev.txt      pytest and ruff for local runs and CI
.github/workflows/ci.yml  Lint and unit tests on push and pull request
docs/TUTORIAL.md          Full step-by-step guide
docs/BOT.md               Sovereign AI Bot Mode (optional): routines, tools, approvals
docs/SPEEDUPS.md          Measured speedups, model decisions, and deploy scripts
docs/speedup_research.md  Source research for the speedups work
```

The Sovereign agent keeps the full conversation in context, so follow-ups like "do that" or "what is my favorite color?" resolve against earlier turns. It can list, read, and search documents; run a long map/merge job; write or edit versioned files under the Sovereign AI folder (no shell); search the web; generate an image; and build, check, and fix a glossary or term list. After it drafts a list or summary it can verify against the source and correct itself, up to a small step cap. If Open WebUI Memory is enabled, lasting facts are injected into the assistant's context.

## Running tests

From a clone of this repo, with Python 3.11 or newer:

```bash
python -m pip install -r requirements-dev.txt
ruff check .
pytest
```

`pytest` collects `tests/` only. `lib/test_routes.py` is the copy the Windows deploy step runs; the cases it executes live in `tests/test_routes.py`. You can also run that file directly: `python tests/test_routes.py`.

These are unit tests. They do not start Ollama, Open WebUI, ComfyUI, or a GPU. `tests/test_router_knn.py` has one optional MiniLM check, marked `needs_model`, which skips unless `sentence-transformers` is installed and the encoder loads. The Windows `_winapi` sandbox check skips on other systems. CI runs `pytest -m "not needs_model and not needs_gpu and not needs_services"`.

![pytest collecting and passing from the repo root](docs/images/pytest-cli.png)

## Privacy

- Bind Ollama, Open WebUI, Docling Serve, and ComfyUI to `127.0.0.1`.
- Do not commit `webui.db`, `.webui_secret_key`, API keys, or chat data.
- The agent is written to write only under `Documents\Sovereign AI` and to read that folder plus files you uploaded in the current chat.
- Community Functions and Tools on the Open WebUI site are arbitrary Python that runs as your Windows user. Read the code before you install any.

## License

MIT. See [LICENSE](LICENSE). llama.cpp, ComfyUI, Ollama, Open WebUI, Docling, and the model weights have their own licenses.


## Speedups

See [docs/SPEEDUPS.md](docs/SPEEDUPS.md) for the faster router, agent loop fixes, model config, and the Windows deploy/rollback scripts.
