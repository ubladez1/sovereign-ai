# Build a private local AI on a Windows gaming PC

This guide shows how to put a private, local assistant on a Windows PC with an NVIDIA GPU. The stack runs on your machine. Your chats, uploads, and manuscripts stay there. You can reach the same chat page from your phone over a private Tailscale network, without opening firewall ports.

The design is modeled on a single main assistant that routes each request itself: a fast small model for short replies and images you upload, a stronger mid-size model for conversation and long documents, a larger model for multi-step work, local web search when a question needs current information, and (optionally) local image generation.

It is a good tutorial if you want a practical, opinionated path rather than a catalog of every local-AI project. The steps below are the ones that actually worked, including the mistakes that cost time. You can substitute models or skip image generation and still have a useful system.

The code that implements sections 6 through 9 lives in this repository: the Open WebUI pipes, the on-disk engine, the Windows launchers, and the ComfyUI workflow. After you finish the service install, copy those files in as described in the [README](../README.md) and in sections 6.3 and 7.

## What you will end up with

- [Ollama](https://ollama.com/) serving local models on the GPU
- [Open WebUI](https://docs.openwebui.com/) as the chat page, auto-started at logon, listening only on `127.0.0.1`
- [Docling Serve](https://github.com/docling-project/docling-serve) for GPU document reading
- DuckDuckGo web search, used only when a question needs the internet
- Phone access through Tailscale Serve over HTTPS
- A chunked long-document pipeline that extracts, summarizes, checks, and corrects
- An Open WebUI Pipe (called Sovereign here) that picks tools and models for you
- Organized output under `Documents\Sovereign AI`, not on the Desktop

## Hardware and software you need

This path is aimed at a Windows gaming PC with an **NVIDIA RTX GPU with 16GB of VRAM** and **32GB of system RAM**. A bit more RAM helps when a model is larger than VRAM and overflows into memory. You need a recent NVIDIA driver. On newer RTX 50-series (Blackwell) cards, install a current Game Ready or Studio driver before you install PyTorch.

You will also need:

- Windows 10 or 11
- An Administrator command prompt or Terminal for a few steps (Tailscale Serve, and sometimes scheduled tasks)
- [uv](https://docs.astral.sh/uv/) to install Python tools without fighting the system Python
- [Tailscale](https://tailscale.com/) if you want phone access
- The PC left on and awake during model downloads and long document jobs

# 1. Ollama, models, and GPU tuning

## 1.1 Install Ollama

Download the Windows installer from [ollama.com](https://ollama.com/) and run it. The app should start in the system tray and listen on `http://127.0.0.1:11434`. In PowerShell:

```powershell
ollama --version
curl http://127.0.0.1:11434/api/tags
```

This guide was built on Ollama 0.40.16. Later versions should work, and may load models that this version could not.

## 1.2 Pull the models

Three models cover the jobs in this stack:

```powershell
ollama pull gemma4:26b-a4b-it-qat
ollama pull nemotron-3.5-bolt:e4b
ollama pull nemotron-3.5-lightning
```

Use them this way:

- **Gemma 4 26B A4B QAT** (`gemma4:26b-a4b-it-qat`) is the main brain. It handles conversation, writing, document questions, long-document work, and answers that follow a web search.
- **Nemotron 3.5 Bolt e4b** (`nemotron-3.5-bolt:e4b`) is the small, fast model. It stays fully in 16GB of VRAM, routes requests, reads uploaded images, and answers short factual questions.
- **Nemotron 3.5 Lightning** (`nemotron-3.5-lightning:latest`) is the larger agent-style model for multi-step plans. On a 16GB card it will not fit entirely in VRAM, so Ollama will overflow the rest into system RAM.

The Gemma tag above is Google's quantization-aware-trained (QAT) build, which is the main chat model in this repository. If you would rather run Gemma on llama.cpp's `llama-server`, which can also use the small MTP drafter for faster generation, it uses Google's QAT q4_0 GGUF instead of an Ollama tag. See [1.7](#17-download-links-for-the-models) for the download links and [SPEEDUPS.md](SPEEDUPS.md) for the measured results.

Do not pull `nemotron-3.5-bolt:latest` (the large Bolt tag) until you know your Ollama version can load it. On 0.40.16 that tag crashed on load. The `e4b` tag is the one that works.

A quick check that a model responds:

```powershell
ollama run gemma4:26b-a4b-it-qat "Reply with one short sentence: Gemma is ready."
```

## 1.3 Why these models (US and allied sources)

The models above come from US or allied labs and are licensed for local use:

- Gemma is from Google (United States).
- Nemotron is from NVIDIA (United States).
- The optional image model, FLUX.1 schnell, is from Black Forest Labs (Germany) under the Apache 2.0 license.

That is a deliberate choice if you are working on unpublished writing or anything you do not want sent to a random third-party host. Stick to licenses that allow local use, and be cautious with community fine-tunes whose training data and origin you cannot verify.

## 1.4 Set the context length and other environment variables

Ollama's default context window is too short for PDF and retrieval work. A 16,384-token context is a practical default on 16GB. Set these as **User** environment variables in PowerShell:

```powershell
[Environment]::SetEnvironmentVariable('OLLAMA_CONTEXT_LENGTH','16384','User')
[Environment]::SetEnvironmentVariable('OLLAMA_MAX_LOADED_MODELS','2','User')
[Environment]::SetEnvironmentVariable('OLLAMA_KEEP_ALIVE','5m','User')
[Environment]::SetEnvironmentVariable('OLLAMA_FLASH_ATTENTION','1','User')
[Environment]::SetEnvironmentVariable('OLLAMA_KV_CACHE_TYPE','q8_0','User')
[Environment]::SetEnvironmentVariable('OLLAMA_NUM_PARALLEL','1','User')
```

Setting a User variable does **not** change a process that is already running, and a scheduled task or tray app may not see new variables until it is started from a fresh session. After you set them, quit Ollama completely and start it again with the variables in the same session (see the next section and the troubleshooting notes).

## 1.5 Valid tuning combinations

Two settings interact and will break the server if you combine them wrongly:

| Flash attention (`OLLAMA_FLASH_ATTENTION`) | KV cache (`OLLAMA_KV_CACHE_TYPE`) | Result |
| --- | --- | --- |
| `1` (on) | `q8_0` | Valid and recommended. Quantized KV cache saves VRAM. Flash attention is required for `q8_0`. |
| `1` (on) | `f16` | Valid. Uses more VRAM for the KV cache. |
| `0` (off) | `f16` | Valid. Slower or more memory-hungry, but stable. |
| `0` (off) | `q8_0` | **Invalid.** This combination can make `llama-server` fail and return HTTP 500 errors from models such as Gemma. |

`OLLAMA_NUM_PARALLEL` is a tradeoff, not a free speedup. A value of `2` reserves KV-cache room for two requests at once, which is useful if you really need two jobs to overlap. On 16GB it also made the main model substantially slower in testing (on the order of 90 tokens per second down to about 50). For a single-user PC, leave `OLLAMA_NUM_PARALLEL=1`.

## 1.6 Restart Ollama so the settings actually apply

Quit the tray app, then make sure both `ollama` and `llama-server` are gone. A leftover `llama-server.exe` will keep holding VRAM.

```powershell
Get-Process | Where-Object { $_.Name -match '^(ollama|llama-server)$' -or $_.ProcessName -eq 'ollama app' } |
  Stop-Process -Force -ErrorAction SilentlyContinue
Start-Sleep -Seconds 2
Get-Process -Name Ollama,llama-server,'ollama app' -ErrorAction SilentlyContinue | Stop-Process -Force
```

Start Ollama again with the variables set in the same PowerShell process:

```powershell
$env:OLLAMA_CONTEXT_LENGTH     = '16384'
$env:OLLAMA_MAX_LOADED_MODELS  = '2'
$env:OLLAMA_KEEP_ALIVE         = '5m'
$env:OLLAMA_FLASH_ATTENTION    = '1'
$env:OLLAMA_KV_CACHE_TYPE      = 'q8_0'
$env:OLLAMA_NUM_PARALLEL       = '1'

$exe = "$env:LOCALAPPDATA\Programs\Ollama\ollama app.exe"
if (-not (Test-Path $exe)) { $exe = "$env:LOCALAPPDATA\Programs\Ollama\Ollama.exe" }
Start-Process -FilePath $exe
```

Wait until `http://127.0.0.1:11434/api/tags` responds, then confirm a model still runs.

## 1.7 Download links for the models

The `ollama pull` commands in [1.2](#12-pull-the-models) are enough to run the stack. The pages below are the official download pages for the same models, plus the original BF16 weights if you want to keep an archive copy, the embedding and reranker models, and the image model from section 9.

**BF16 and the files you run.** BF16 (bfloat16) is the precision the labs released. The Ollama tags and GGUF files that Ollama and llama.cpp run on a 16GB card are 4-bit conversions of those weights. You do not need the BF16 files to follow this guide. Download them if you want the original release stored locally so you can reconvert it later.

| Role | Download | Size | What it is for |
| --- | --- | --- | --- |
| Main chat, original BF16 | [google/gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it) | 51.6 GB | Original Gemma 4 26B A4B instruct weights (archive copy) |
| Main chat, Ollama (QAT) | [gemma4 tags](https://ollama.com/library/gemma4/tags) (`gemma4:26b-a4b-it-qat`) | 16 GB | The main-brain QAT tag pulled in 1.2 |
| Main chat, QAT GGUF | [google/gemma-4-26B-A4B-it-qat-q4_0-gguf](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | 14.4 GB, plus a 1.2 GB vision projector | Google's 4-bit QAT file, used to run Gemma on llama.cpp `llama-server` |
| Main chat, Ollama (non-QAT) | [gemma4](https://ollama.com/library/gemma4) (`gemma4:26b`) | 16 GB | The standard (non-QAT) Gemma 4 26B tag, an optional alternative to the QAT tag pulled in 1.2 |
| QAT checkpoint in BF16 | [google/gemma-4-26B-A4B-it-qat-q4_0-unquantized](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized) | 51.6 GB | The QAT-trained weights stored at BF16 (archive copy) |
| MTP drafter (optional) | [google/gemma-4-26B-A4B-it-assistant](https://huggingface.co/google/gemma-4-26B-A4B-it-assistant) and the [Unsloth MTP GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF/tree/main/MTP) | 0.8 GB safetensors; 0.5 GB Q8_0 GGUF | Small draft model that speeds up Gemma with speculative decoding in llama-server. Measured results are in [SPEEDUPS.md](SPEEDUPS.md) |
| Fast small model, Ollama | [nemotron-3.5-bolt tags](https://ollama.com/library/nemotron-3.5-bolt/tags) (`nemotron-3.5-bolt:e4b`) | 7.2 GB | Routing, uploaded images, short answers |
| Fast small model, BF16 | [nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16) | 16.1 GB | Original Bolt E4B weights (archive copy) |
| Larger agent model, Ollama | [nemotron-3.5-lightning](https://ollama.com/library/nemotron-3.5-lightning) | 19 GB | Multi-step plans; overflows 16GB of VRAM into system RAM |
| Larger agent model, BF16 | [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) | 65.8 GB | Original Lightning 30B-A3B weights (archive copy) |
| Embeddings | [nomic-embed-text](https://ollama.com/library/nomic-embed-text) (Ollama) and [nomic-ai/nomic-embed-text-v1.5](https://huggingface.co/nomic-ai/nomic-embed-text-v1.5) | 274 MB in Ollama; 0.55 GB safetensors | Turns document chunks and questions into vectors for search |
| Reranker | [ibm-granite/granite-embedding-reranker-english-r2](https://huggingface.co/ibm-granite/granite-embedding-reranker-english-r2) | 0.6 GB | Reorders retrieved passages so the best matches come first |
| Images, ComfyUI pack | [Comfy-Org/Flux-1-Schnell](https://huggingface.co/Comfy-Org/Flux-1-Schnell) | 17.2 GB (fp8) | The checkpoint section 9 downloads; no login needed |
| Images, official | [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | 23.8 GB (BF16) | Official release. Gated: accept the license on the page, then download with a Hugging Face account |

Sizes are the download size of the model files. The optional embedding and reranker models are used by Open WebUI's document search; see [SPEEDUPS.md](SPEEDUPS.md) for the settings.

### Optional: bigger models for more hardware

These are not needed on a 16GB card. They are the next step up if you later have more VRAM or system memory.

| Model | Download | Size | Hardware |
| --- | --- | --- | --- |
| Gemma 4 31B instruct, BF16 | [google/gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it) | 62.6 GB | Needs more than 16GB of VRAM |
| Nemotron 3.5 Bolt 74B, BF16 | [nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16) | 149.8 GB | A 4-bit copy can run with about 64GB of system RAM if the expert layers stay in RAM (MoE offload), or comfortably on a 128GB unified-memory machine |

# 2. Open WebUI with uv, a hidden logon task, and localhost only

## 2.1 Install uv

Open WebUI is run with uv so you do not depend on whatever Python happens to be on PATH. A current Windows install may offer Python 3.14, which Open WebUI did not support when this was set up. Pin Python 3.11.

```powershell
winget install --id astral-sh.uv -e
```

If you prefer the official script:

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen the terminal so `uv` and `uvx` are on PATH, then check:

```powershell
uv --version
uvx --python 3.11 python --version
```

The second command should print Python 3.11.x, not 3.14.

## 2.2 Data directory and first start

Keep Open WebUI's database and uploads out of a temporary folder:

```powershell
mkdir $env:USERPROFILE\open-webui-data
mkdir $env:LOCALAPPDATA\AIStack\logs
```

From a regular (non-admin) PowerShell window:

```powershell
$env:DATA_DIR = "$env:USERPROFILE\open-webui-data"
uvx --python 3.11 open-webui@latest serve --host 127.0.0.1 --port 8080
```

The `--host 127.0.0.1` flag matters. The default can bind on all interfaces. Binding to localhost means the chat page is not reachable from other machines on your LAN unless you deliberately proxy it (Tailscale Serve, later).

Open [http://127.0.0.1:8080](http://127.0.0.1:8080) and create the first local admin account. Point Open WebUI at the local Ollama server (`http://127.0.0.1:11434`) if it is not detected automatically. Confirm `gemma4:26b-a4b-it-qat` and the Nemotron models appear.

Optional but useful: under Settings, then Personalization, turn on built-in **Memory** so the assistant can remember preferences across chats. The Sovereign pipe reads those memories from Open WebUI and adds them to the model context. Within a chat, the pipe also sends the full conversation (trimmed to fit the local context window) on every turn, including the agent, web, and document paths, so follow-ups work without repeating yourself.

## 2.3 A permanent start script

Save this as `%LOCALAPPDATA%\AIStack\start-open-webui.cmd`:

```bat
@echo off
setlocal EnableExtensions
title Open WebUI
chcp 65001 >nul
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set "DATA_DIR=%USERPROFILE%\open-webui-data"
set "LOGDIR=%LOCALAPPDATA%\AIStack\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
if not exist "%DATA_DIR%" mkdir "%DATA_DIR%"
set CONTENT_EXTRACTION_ENGINE=docling
set DOCLING_DO_OCR=false
set DOCLING_FORCE_OCR=false
set DOCLING_PARAMS={"do_ocr":false,"force_ocr":false}
echo [%DATE% %TIME%] Starting Open WebUI >> "%LOGDIR%\open-webui.log"
uvx --python 3.11 open-webui@latest serve --host 127.0.0.1 --port 8080 >> "%LOGDIR%\open-webui.log" 2>&1
echo [%DATE% %TIME%] Open WebUI exited with code %ERRORLEVEL% >> "%LOGDIR%\open-webui.log"
```

The Docling-related variables prepare for section 3. They are safe to include now. They simply tell Open WebUI not to OCR text PDFs once Docling is connected.

## 2.4 Hidden VBS wrapper

A `.cmd` file launched from Task Scheduler often flashes a console window at logon. A one-line VBScript starts it hidden (window style `0`):

Save this as `%LOCALAPPDATA%\AIStack\start-open-webui-hidden.vbs`:

```vb
Set sh = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
sh.Run """" & dir & "\start-open-webui.cmd""", 0, False
```

## 2.5 Task Scheduler logon task

Create a task that runs at logon as your user, with a short delay so Ollama can come up first.

In Task Scheduler (taskschd.msc):

1. Create Task (not a basic task). Name it `AIStack-OpenWebUI`.
2. Trigger: **At logon**, for your user, with a delay of 20 to 40 seconds.
3. Action: start `wscript.exe` with the argument `"%LOCALAPPDATA%\AIStack\start-open-webui-hidden.vbs"`, and set the working directory to `%LOCALAPPDATA%\AIStack`.
4. Settings: allow the task to run on demand, run only when the user is logged on, do not stop the task if it runs long (this is a server, not a short script). Restart on failure a few times if you like.

Or from a command prompt:

```powershell
schtasks /Create /TN AIStack-OpenWebUI /SC ONLOGON /DELAY 0000:30 /F /TR "wscript.exe \"%LOCALAPPDATA%\AIStack\start-open-webui-hidden.vbs\""
```

You may need to open the task in the GUI afterward to confirm it runs as your interactive user and has no execution time limit.

Test it:

```powershell
schtasks /Run /TN AIStack-OpenWebUI
curl http://127.0.0.1:8080/health
```

# 3. Docling Serve on the GPU

Open WebUI can extract PDFs itself, but a CPU pass with OCR on a long text PDF can take around **six minutes**. Running [Docling Serve](https://github.com/docling-project/docling-serve) on the GPU, with OCR turned off for text PDFs, cut that to about **25 seconds** on a file several hundred pages long.

## 3.1 Install into a dedicated venv

```powershell
uv venv --python 3.11 "$env:LOCALAPPDATA\AIStack\docling-venv"
$py = "$env:LOCALAPPDATA\AIStack\docling-venv\Scripts\python.exe"
uv pip install --python $py docling-serve
```

## 3.2 Install a CUDA PyTorch build (Blackwell needs recent wheels)

A CPU-only `torch` wheel will silently keep Docling on the CPU. For RTX 50-series (Blackwell) you need a recent CUDA build: **cu128 or newer**. If a new CPU build of torch is already installed, an older cu128 index may not replace it. In that case, install from the cu132 (or later) index:

```powershell
uv pip install --python $py --upgrade --reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu132
```

If cu132 is not available in your environment, try `cu128` or `cu134` the same way. Then verify:

```powershell
& $py -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

You want `True` and the name of your NVIDIA GPU. If you see `False`, Docling will fall back to the CPU and the six-minute times will come back.

## 3.3 Start script, bound to localhost

`docling-serve run` defaults to `0.0.0.0`. Bind it to localhost. Save this as `%LOCALAPPDATA%\AIStack\start-docling-serve.cmd`:

```bat
@echo off
setlocal EnableExtensions
title Docling Serve
chcp 65001 >nul
set "VENV=%LOCALAPPDATA%\AIStack\docling-venv"
set "LOGDIR=%LOCALAPPDATA%\AIStack\logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%"
set "DOCLING_DEVICE=cuda"
"%VENV%\Scripts\python.exe" -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
  echo CUDA not available, falling back to CPU
  echo CUDA not available, falling back to CPU >> "%LOGDIR%\docling-serve.log"
  set "DOCLING_DEVICE=cpu"
) else (
  set "DOCLING_DEVICE=cuda"
)
echo [%DATE% %TIME%] Starting docling-serve device=%DOCLING_DEVICE% >> "%LOGDIR%\docling-serve.log"
"%VENV%\Scripts\docling-serve.exe" run --host 127.0.0.1 --port 5001 >> "%LOGDIR%\docling-serve.log" 2>&1
```

Add a hidden VBS wrapper (`start-docling-hidden.vbs`) using the same pattern as Open WebUI, and a logon task named `AIStack-DoclingServe` with a short delay. Start it:

```powershell
schtasks /Run /TN AIStack-DoclingServe
curl http://127.0.0.1:5001/health
```

Unload large Ollama models first if the GPU is full. Docling and Gemma both want most of a 16GB card.

## 3.4 Point Open WebUI at Docling, and turn OCR off for text PDFs

In Open WebUI, set the content extraction engine to Docling and the Docling server URL to `http://127.0.0.1:5001`. Set `do_ocr` and `force_ocr` to false (the start script already exports `DOCLING_DO_OCR=false`, `DOCLING_FORCE_OCR=false`, and `DOCLING_PARAMS={"do_ocr":false,"force_ocr":false}`).

OCR is the right tool for a scanned, image-only PDF. For a normal text PDF it is slow and unnecessary. If a file really is scanned, turn OCR on for that job, or use a dedicated OCR path. The document engine in this project refuses a PDF that yields almost no text, rather than silently inventing content.

Restart the Open WebUI task after changing the start script so the new environment variables take effect.

# 4. DuckDuckGo web search

Turn on web search in Open WebUI (Admin or Settings, then Web Search). Choose **DuckDuckGo** as the engine. That keeps search with a provider that does not require an API key.

The auto-router should call search only when a question needs current information (news, today's date, live scores, "look this up online"). Ordinary chat and private document work should stay offline.

Search queries do leave your machine. Treat web search as an explicit exception to the "nothing leaves the PC" rule, not as something that should run on every turn.

If you later add a custom Pipe, you can call DuckDuckGo from it as well (Open WebUI's `search_duckduckgo` helper, or the `ddgs` / `duckduckgo_search` package). Prefer one path and cite sources in the answer.

# 5. Phone access with Tailscale Serve

Do not open inbound firewall ports, and do not bind Open WebUI to `0.0.0.0` in order to reach it from a phone. Use Tailscale Serve. Serve proxies `http://127.0.0.1:8080` to an HTTPS URL that is reachable only by devices in your tailnet.

## 5.1 On the PC

1. Install [Tailscale](https://tailscale.com/download) and sign in. Enable **MagicDNS** and **HTTPS certificates** in the tailnet admin console. Serve will prompt if HTTPS is not enabled yet.
2. Confirm Open WebUI is bound to `127.0.0.1:8080`.
3. If you previously created a Windows Firewall inbound rule for port 8080, delete it.
4. From an Administrator terminal:

```powershell
tailscale serve --bg 8080
tailscale serve status
```

`--bg` writes a persistent Serve config that survives closing the terminal and rebooting. The status output shows a URL of the form `https://<device-name>.<tailnet>.ts.net`. Use that URL only from your own devices. Do not put it in a public tutorial or a screenshot you share.

This is **Serve**, not **Funnel**. Funnel would publish the same service on the public internet. Do not enable Funnel for a local chat UI that holds your files.

To stop Serve later:

```powershell
tailscale serve off
```

## 5.2 On GrapheneOS or Android

Install the official Tailscale app, sign in to the same tailnet, and connect.

Three settings matter, especially on GrapheneOS:

- **Battery unrestricted.** In Android settings, find Tailscale and set battery use to Unrestricted. Otherwise the OS will freeze the VPN in the background and the chat page will time out.
- **Always-on VPN.** In the system's VPN settings, enable always-on (and, if you want, block connections without VPN). That keeps the phone on the tailnet after doze or a reboot.
- **Type `https://` explicitly.** Tailscale Serve is HTTPS. Some mobile browsers may try `http://` if you enter only the hostname, and that will fail. Bookmark the full `https://<device-name>.<tailnet>.ts.net` URL.

The first visit may ask you to sign in to Open WebUI with the same local account you created on the PC.

# 6. The long-document chunked pipeline

## 6.1 Why ordinary chat RAG fails on a whole long document

Open WebUI's built-in RAG embeds a document and, for each question, retrieves a handful of similar chunks. That is fine for "what does page 12 say about X?" It is a poor fit for jobs that need the whole document, such as a term list, a full summary, a timeline, or a check of every item in a notes file.

Two limits show up immediately:

- A 16,384-token context cannot hold a PDF of several hundred pages.
- Retrieval only sees the passages closest to the query. Terms and events that never make it into those passages are invisible, so the model invents, omits, or contradicts the source.

The fix is a pipeline that walks the **entire** document in overlapping chunks, then merges, checks, and corrects against the source.

## 6.2 The passes

A practical pipeline looks like this:

1. **Extract text on the PC.** Prefer Docling (GPU, OCR off for text PDFs). Keep page markers. If a PDF is a normal text file, this should take tens of seconds, not minutes.
2. **Chunk the text.** About 3,500 words per chunk, with a 200-word overlap so names at a boundary are not split away.
3. **Summary pass.** A fast model (Bolt) summarizes each chunk, then those section summaries are combined into a short global summary of the whole document. This global summary is context, not the final deliverable.
4. **Per-chunk extraction with global context.** The main model (Gemma) reads each chunk together with the global summary and extracts what you asked for: key terms, a running summary, a timeline, action items, and so on. The global summary helps it resolve a pronoun, acronym, or name that was introduced many pages earlier.
5. **Merge.** Deduplicate names and variant spellings, reconcile conflicting one-line definitions, and produce a single list or document.
6. **Check against the source.** Every entry is compared back to the source document in chunks. Label each one supported, partly supported, not supported, or not found, and keep a short quotation plus a page or section reference.
7. **Fix.** Rewrite unsupported or missing entries from the source's actual sentences. Drop or flag entries that cannot be grounded. Never overwrite the original file; write a versioned copy and a changelog.

Stream real status to the chat ("Checking 40 of 165 entries") instead of letting the model guess how long the job will take.

## 6.3 How this is exposed in the UI

Those steps are wrapped as an Open WebUI **Pipe** (a small Python plugin). The Long Document pipe in this repository provides four modes: glossary (a term list), summary, check, and fix. After a glossary or summary is built, check-and-fix runs automatically unless you turn that off with the `AUTO_VERIFY` valve.

The general-purpose agent in the next section can call the same building blocks as tools, so you can say "correct my notes against this report" or "list every requirement in this contract and verify it" without picking a special mode.

To install the code from this repository:

1. Copy the engine into Open WebUI's data directory. From a clone, run `scripts\windows\install-lib.ps1`, or copy `lib\*.py` into `%USERPROFILE%\open-webui-data\lib`.
2. In Open WebUI, open **Admin > Functions**, create a Function of type Pipe, and paste [`openwebui/functions/long_document_pipe.py`](../openwebui/functions/long_document_pipe.py). Enable it.
3. The heavy logic stays on disk in [`lib/glossary_engine.py`](../lib/glossary_engine.py) (chunking, extraction, merge, check, and fix). The pipe is a thin wrapper that streams status and saves files under `Documents\Sovereign AI`.
4. You can also drive the same engine from a terminal with [`lib/build_glossary.py`](../lib/build_glossary.py): `python build_glossary.py build --input path\to\document.pdf`.

# 7. The auto-routing Sovereign Pipe and general agent tools

The goal is that a new chat opens on one assistant, and you just talk to it. You should not have to switch models by hand for "quick question," "summarize this document," or "search the web."

## 7.1 How routing works

A small classifier (rules first, Bolt as a backup) looks at the message, the attachments, and whether an image is present. It then picks a route, for example:

- Quick factual question, no files: Bolt
- Uploaded image to interpret: Bolt
- Normal conversation or writing: Gemma
- Question about a short attached file: Gemma, after the file is extracted
- Long-document extraction, summary, or check: the document pipeline with Gemma
- Needs current information: DuckDuckGo, then Gemma to answer with sources
- Multi-step plan or tool-using work: the agent loop (Gemma or Lightning)
- "Draw me a picture": local image generation, once that is installed

A short status line at the top of the reply ("Route: Long-document check (Gemma 4 26B)") makes the choice visible. Refresh an already-open tab after you install or update a Pipe.

Default the UI model to this Pipe so new chats start there.

## 7.2 General tools the agent can combine

Fixed modes are not enough. If you only add a "check" mode, you will be back later to add a "fix" mode, then a "timeline" mode. Give the assistant a small set of tools and let it plan:

- **list_files** — uploads in this chat, plus files already saved under the Sovereign AI folder
- **read_file** — read an upload or a saved file, optionally a page or section range
- **search_document** — keyword, fuzzy, or embedding search with quoted passages and page or section references
- **run_long_task** — map an instruction over every section of a long document and merge the results (timelines, people or entity lists, action items)
- **write_file** / **edit_file** — save or revise a file under the Sovereign AI folder; always versioned, never overwriting the original
- **web_search** — DuckDuckGo, only when the answer depends on the internet
- **generate_image** — local FLUX, when that service is running
- **build_list**, **check_list**, **fix_list** — the specialized pipeline, including automatic verify-and-fix

The agent has no shell and must not read or write outside the Sovereign AI folder and the files you uploaded in that chat. After it drafts a list or summary, it should verify against the source and correct itself before it finishes, then report a short line such as "verified: N supported, N corrected, N removed."

A 26-billion-parameter model plans less reliably than a frontier cloud model. Test it on tasks you have not pre-programmed, and treat tool use as an assistant that still needs a visible paper trail, not as a perfect intern.

The implementation is in this repository:

- [`openwebui/functions/sovereign_pipe.py`](../openwebui/functions/sovereign_pipe.py) — the Pipe you paste into Open WebUI. It loads the engine from `%USERPROFILE%\open-webui-data\lib` (or `DATA_DIR\lib`).
- [`lib/intent_router.py`](../lib/intent_router.py) — rules-first routing, with the fast model as a backup classifier.
- [`lib/sovereign_agent.py`](../lib/sovereign_agent.py) — tool declarations and the agent loop.
- [`lib/doc_files.py`](../lib/doc_files.py) and [`lib/sovereign_paths.py`](../lib/sovereign_paths.py) — uploads, path safety, and the `Documents\Sovereign AI` layout.
- [`lib/image_gen.py`](../lib/image_gen.py) — the ComfyUI / FLUX hookup.

Install it the same way as the Long Document pipe: run `scripts\windows\install-lib.ps1`, paste the Sovereign pipe into **Admin > Functions**, enable it, and set it as the default model. [`scripts/windows/set_default_sovereign.py`](../scripts/windows/set_default_sovereign.py) can also set that default in the local Open WebUI database.

Routing, tool declarations, and file-path rules are written to be readable. Community Functions and Tools on the Open WebUI site are arbitrary Python that runs with the privileges of your user account. Do not install one unless you have read the code and have a specific need that these tools do not cover.

# 8. Organized output folders

Do not drop generated files on the Desktop. Create a single root and sort by kind:

```powershell
$root = Join-Path $env:USERPROFILE "Documents\Sovereign AI"
foreach ($name in @('Glossaries','Summaries','Checks','Images','_work')) {
  New-Item -ItemType Directory -Force -Path (Join-Path $root $name) | Out-Null
}
```

The engine in [`lib/sovereign_paths.py`](../lib/sovereign_paths.py) creates this tree automatically. You can override the root with the `SOVEREIGN_ROOT` environment variable.

- **Glossaries** — extracted term lists, other structured lists, and their changelogs
- **Summaries** — summaries, timelines, and other whole-document write-ups
- **Checks** — verification reports
- **Images** — local image outputs
- **_work** — temporary per-job files (chunk summaries, raw model output)

If the user already has a manuscript or source PDF somewhere else, leave it there. The assistant should write only into this tree. Use versioned names (`report.md`, then `report_v2.md`) so a new run cannot overwrite the original. Point the Pipe's output valve at this folder.

# 9. Image generation with ComfyUI and FLUX.1 schnell

**Status: included in this repository.** The recommended model is **FLUX.1 schnell** from Black Forest Labs, using the official Comfy-Org fp8 checkpoint (Apache 2.0). It is not a hosted cloud API. The download is large, typically around 15GB. On a 16GB-class NVIDIA GPU, a 1024x1024 image often takes on the order of half a minute; times vary with the card and driver. The router unloads the chat models first and frees ComfyUI's memory afterward, because Gemma and FLUX will not share 16GB of VRAM comfortably. Expect a short pause when you switch from chat to images or back.

You can run the installer, or follow the outline by hand.

Automated path, from a clone of this repo:

```powershell
python .\scripts\windows\install_comfyui.py
```

That script clones ComfyUI into `%LOCALAPPDATA%\AIStack\ComfyUI`, creates a Python 3.11 venv, installs a CUDA PyTorch build, downloads the fp8 checkpoint, writes [`scripts/windows/start-comfyui.cmd`](../scripts/windows/start-comfyui.cmd) and its hidden VBS wrapper, and registers the `AIStack-ComfyUI` logon task for the current user.

Manual outline:

1. Clone [ComfyUI](https://github.com/comfyanonymous/ComfyUI) into `%LOCALAPPDATA%\AIStack\ComfyUI`.
2. Create a Python 3.11 venv and install a CUDA `torch` (cu132 or another current CUDA index that works on your GPU), then the rest of ComfyUI's requirements, skipping a second CPU torch install.
3. Download `flux1-schnell-fp8.safetensors` from the [Comfy-Org/Flux-1-Schnell](https://huggingface.co/Comfy-Org/Flux-1-Schnell) repository into `ComfyUI\models\checkpoints`. That all-in-one file already includes the text encoders, so you do not need a separate CLIP-L or T5-XXL download. The official Black Forest Labs release is [black-forest-labs/FLUX.1-schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell); it is gated, so accept its license on the page first. Resume-friendly `curl -L -C -` is more reliable than a one-shot download for a file this large.
4. Copy [`comfyui/flux_schnell_api.json`](../comfyui/flux_schnell_api.json) into `ComfyUI\workflows`.
5. Start ComfyUI only on localhost. The launcher already in this repo is:

```powershell
# or run scripts\windows\start-comfyui.cmd
.\.venv\Scripts\python.exe main.py --listen 127.0.0.1 --port 8188 --disable-auto-launch
```

6. Register the logon task with [`scripts/windows/register-scheduled-tasks.ps1`](../scripts/windows/register-scheduled-tasks.ps1), the same way as Open WebUI and Docling Serve.
7. The Sovereign pipe's `generate_image` tool is implemented in [`lib/image_gen.py`](../lib/image_gen.py). A prompt such as "draw a map of the harbor at dusk" unloads the chat model, calls ComfyUI, saves under `Documents\Sovereign AI\Images`, and shows the picture in the chat.

Do not bind ComfyUI to `0.0.0.0`. It does not need to be on the phone URL unless you later add a second Tailscale Serve path, which is usually unnecessary.

# 10. Lessons and troubleshooting

These are the problems that actually showed up while building the stack.

**Python 3.14 is unsupported.** If `uvx open-webui@latest serve` fails with a mysterious build or dependency error, check `python --version`. Pin the interpreter: `uvx --python 3.11 open-webui@latest serve`. Use 3.11 for the Docling and ComfyUI virtual environments as well.

**A zombie `llama-server` eats VRAM.** Closing the Ollama window, or killing only `ollama.exe`, can leave `llama-server.exe` running. `nvidia-smi` will still show a large chunk of memory in use, and the next model load will fail or thrash. When you restart Ollama, stop both processes, wait a second, and confirm they are gone before starting the app again. Do not restart Ollama in the middle of a long extraction or check run; in-flight requests will come back as HTTP 500s.

**Environment variables do not inherit the way you expect.** User-level variables are not visible to a process that is already running. A tray app started at login, or a scheduled task started before you set the variables, will keep the old (or empty) environment. Put the important `set` / `$env:` lines inside the start script, and when you debug, launch Ollama from a PowerShell session that has just set those variables. After changing them, fully restart the process and check the live environment, not only the System Properties dialog.

**The model will say it will "finish in 5 minutes."** It does not know. Long jobs should publish real progress from the pipeline (chunk 12 of 34, entry 40 of 165). Ignore or suppress time estimates that the language model invents.

**The model answers before extraction finishes.** An early chat path started writing an answer, or claimed the PDF was unreadable, while Docling was still running. The Pipe must wait for extraction, show a status line such as "Reading the PDF…", and only then call the model. Never tell the user a file is unreadable while extraction is still in progress.

**The invalid KV cache and flash-attention combination causes HTTP 500s.** `OLLAMA_KV_CACHE_TYPE=q8_0` requires `OLLAMA_FLASH_ATTENTION=1`. If you turn flash attention off and leave quantized KV on, Gemma (and possibly other models) can crash on load or mid-request with `HTTP Error 500: Internal Server Error`. If you see that after a "tuning" change, check this pair first, then restart Ollama cleanly, then retry. The same 500 can appear if you restart the engine while a check is running; that is a different bug with the same symptom.

**`OLLAMA_NUM_PARALLEL=2` can halve throughput.** It is not a speed boost on a 16GB single-user box. Use `1` unless you have a measured reason to do otherwise.

**The large Bolt tag may not load.** If `nemotron-3.5-bolt:latest` crashes immediately, delete it and use `nemotron-3.5-bolt:e4b`. Retry the large tag only after an Ollama upgrade that claims support.

**Docling is slow again.** Check that `torch.cuda.is_available()` is true in the Docling venv, that Ollama is not occupying the whole GPU, and that OCR is off for text PDFs. A CPU-only torch wheel, or OCR left on, will bring back multi-minute runtimes.

**Open WebUI or Docling is reachable from the LAN.** Check the start command for `--host 127.0.0.1`. `docling-serve run` and many other servers default to `0.0.0.0`. Check Windows Firewall for leftover inbound rules.

**The phone cannot open the chat page.** Confirm Tailscale is connected on both devices, Serve is still on (`tailscale serve status`), you typed `https://`, and the Android Tailscale app is allowed to run in the background.

**A long job stopped overnight.** The PC slept or shut down. Set sleep to Never while you run long-document jobs, or use a presentation/awake setting. Logging out of Windows also stops the logon-started tasks.

## Optional: Sovereign AI Bot Mode

Sovereign AI Bot Mode is an optional add-on in this repo. It adds a morning brief, a watched Inbox folder, a jobs inbox (an outside assistant or script can hand SAI jobs through a folder), read-only mail and calendar, Home Assistant control, MCP tools, and a sandboxed Python runner. You don't need it for the base Sovereign AI setup above.

To add it, run `scripts\windows\install-bot.ps1` as a separate step. Every Bot Mode feature stays off until you switch it on in `config\sai_bot.json`. See [docs/BOT.md](BOT.md) for setup, the switches, and the security model.

# 11. Privacy notes

- Chats, uploads, and generated files stay on the PC, except when you deliberately use web search or visit a website.
- Bind Ollama, Open WebUI, Docling Serve, and ComfyUI to `127.0.0.1`. Reach them from other devices only through Tailscale Serve, not by opening firewall ports and not through Tailscale Funnel.
- The first Open WebUI account is a local admin. Treat it like any other password on that machine.
- Do not install unvetted Open WebUI community Functions or Tools. They run as your Windows user and can read your files.
- The agent should only write under `Documents\Sovereign AI` and should only read that folder plus files you uploaded in the current chat.
- Web search queries go to DuckDuckGo. Do not put unpublished manuscript text into a search query.
- Local models are still software you downloaded from the internet. Pull official tags from Ollama or Hugging Face repositories you trust, and prefer licenses that allow local use.
- This setup is strong for private writing and personal notes. It will not match a frontier cloud model on the hardest reasoning. A reasonable split is: private documents and day-to-day chat stay local; difficult, non-private questions can still go to a cloud model if you choose.

## Code in this repository

- Pipes to import: [`openwebui/functions/`](../openwebui/functions/)
- Engine: [`lib/`](../lib/)
- Windows launchers and installers: [`scripts/windows/`](../scripts/windows/)
- ComfyUI workflow: [`comfyui/`](../comfyui/)

## Useful links

- [Ollama](https://github.com/ollama/ollama)
- [Open WebUI documentation](https://docs.openwebui.com/)
- [r/LocalLLaMA](https://www.reddit.com/r/LocalLLaMA/), the main community for running models at home
- [Docling Serve](https://github.com/docling-project/docling-serve)
- [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve)
- [ComfyUI](https://github.com/comfyanonymous/ComfyUI)
- [FLUX.1 schnell (Comfy-Org fp8 pack)](https://huggingface.co/Comfy-Org/Flux-1-Schnell)
- [FLUX.1 schnell (official, gated)](https://huggingface.co/black-forest-labs/FLUX.1-schnell)
- Model download links: [section 1.7](#17-download-links-for-the-models)

This is a map of a working private stack, not a product. Change the models, the folder names, and the Pipe to fit your machine and the work you actually do.
