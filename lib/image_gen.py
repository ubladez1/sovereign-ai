"""Local FLUX.1 schnell generation via ComfyUI. Unloads Ollama first and frees ComfyUI after."""

from __future__ import annotations

import json
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Optional

import sovereign_paths as sp

COMFY = "http://127.0.0.1:8188"
OLLAMA = "http://127.0.0.1:11434"
OUT_DIR = sp.SOVEREIGN_ROOT / "Images"
WORKFLOW_CANDIDATES = [
    sp.AISTACK_DIR / "ComfyUI" / "workflows" / "flux_schnell_api.json",
    sp.DEFAULT_DATA_DIR / "lib" / "flux_schnell_api.json",
    Path(__file__).resolve().parent / "flux_schnell_api.json",
    Path(__file__).resolve().parents[1] / "comfyui" / "flux_schnell_api.json",
]
try:
    import sovereign_models as _models

    KNOWN_OLLAMA = _models.all_ollama_models()
except Exception:
    KNOWN_OLLAMA = ["nemotron-3.5-bolt:e4b", "gemma4:26b-a4b-it-qat", "nemotron-3.5-lightning:latest"]

StatusFn = Callable[[str], None]


def _http_json(method: str, url: str, data: Any = None, timeout: int = 30):
    body = None
    headers = {"Accept": "application/json"}
    if data is not None:
        body = json.dumps(data).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            return resp.status, json.loads(raw.decode()) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            parsed = json.loads(raw.decode()) if raw else {}
        except Exception:
            parsed = {"text": raw.decode("utf-8", errors="replace")[:1000]}
        return e.code, parsed
    except Exception as e:
        return 0, {"error": str(e)}


def nvidia_mem() -> str:
    import subprocess

    cp = subprocess.run(
        "nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits",
        shell=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=10,
    )
    return (cp.stdout or "").strip()


def unload_ollama(on_status: StatusFn | None = None) -> list[str]:
    if on_status:
        on_status("Unloading Ollama models so image generation can use the GPU…")
    st, data = _http_json("GET", f"{OLLAMA}/api/ps", timeout=10)
    names = []
    if st == 200 and isinstance(data, dict):
        names = [m.get("name") or m.get("model") for m in (data.get("models") or []) if m.get("name") or m.get("model")]
    if not names:
        names = list(KNOWN_OLLAMA)
    done = []
    for name in names:
        code, _ = _http_json(
            "POST",
            f"{OLLAMA}/api/generate",
            data={"model": name, "prompt": "", "keep_alive": 0, "stream": False},
            timeout=60,
        )
        done.append(f"{name}:{code}")
    try:  # a resident llama-server (e.g. Gemma + MTP) also holds the GPU
        import llm_backend

        done += [f"llama-server:{n}:stopped" for n in llm_backend.stop_all_profiles()]
    except Exception:
        pass
    time.sleep(2)
    return done


def free_comfy(on_status: StatusFn | None = None) -> tuple[int, Any]:
    if on_status:
        on_status("Freeing ComfyUI GPU memory…")
    return _http_json(
        "POST",
        f"{COMFY}/free",
        data={"unload_models": True, "free_memory": True},
        timeout=30,
    )


def load_workflow() -> dict:
    for p in WORKFLOW_CANDIDATES:
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    raise RuntimeError("FLUX schnell workflow JSON was not found.")


def apply_inputs(workflow: dict, prompt: str, width: int, height: int, steps: int, seed: int) -> dict:
    wf = json.loads(json.dumps(workflow))  # deep copy
    for node in wf.values():
        if not isinstance(node, dict):
            continue
        ctype = node.get("class_type")
        inputs = node.setdefault("inputs", {})
        if ctype == "CLIPTextEncode" and inputs.get("text") in {"Prompt", "prompt", ""}:
            # only fill the positive (non-empty placeholder or first unused)
            pass
    # Prefer explicit node ids used in our workflow file
    if "6" in wf and wf["6"].get("class_type") == "CLIPTextEncode":
        wf["6"]["inputs"]["text"] = prompt
    elif "4" in wf and wf["4"].get("class_type") == "CLIPTextEncode":
        wf["4"]["inputs"]["text"] = prompt
    else:
        for node in wf.values():
            if node.get("class_type") == "CLIPTextEncode":
                # set the first positive encode
                if node.get("inputs", {}).get("text") not in {""}:
                    node["inputs"]["text"] = prompt
                    break
        else:
            for node in wf.values():
                if node.get("class_type") == "CLIPTextEncode":
                    node["inputs"]["text"] = prompt
                    break
    # latent size
    for node in wf.values():
        if node.get("class_type") in {"EmptySD3LatentImage", "EmptyLatentImage"}:
            node["inputs"]["width"] = width
            node["inputs"]["height"] = height
            node["inputs"]["batch_size"] = 1
    for node in wf.values():
        if node.get("class_type") == "KSampler":
            node["inputs"]["seed"] = seed
            node["inputs"]["steps"] = steps
    return wf


def _wait_history(prompt_id: str, timeout: int = 300) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        st, data = _http_json("GET", f"{COMFY}/history/{prompt_id}", timeout=15)
        if st == 200 and isinstance(data, dict) and prompt_id in data:
            rec = data[prompt_id]
            status = (rec.get("status") or {})
            if status.get("completed") or rec.get("outputs"):
                if status.get("status_str") == "error":
                    msgs = status.get("messages") or []
                    err = next((m for m in msgs if isinstance(m, (list, tuple)) and m and m[0] == "execution_error"), None)
                    raise RuntimeError(f"ComfyUI failed: {err or msgs}")
                return rec
        time.sleep(0.7)
    raise TimeoutError(f"ComfyUI prompt {prompt_id} did not finish in {timeout}s")


def _download_image(image_info: dict, dest: Path) -> Path:
    q = urllib.parse.urlencode(
        {
            "filename": image_info.get("filename"),
            "subfolder": image_info.get("subfolder") or "",
            "type": image_info.get("type") or "output",
        }
    )
    url = f"{COMFY}/view?{q}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as resp:
        dest.write_bytes(resp.read())
    return dest


def generate(
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    steps: int = 4,
    seed: int | None = None,
    on_status: StatusFn | None = None,
) -> dict[str, Any]:
    import random

    if not prompt.strip():
        raise RuntimeError("No image prompt was given.")
    seed = int(seed) if seed is not None else random.randint(0, 2**32 - 1)
    unloaded = unload_ollama(on_status)
    vram_before = nvidia_mem()
    t0 = time.time()
    try:
        # health
        st, _ = _http_json("GET", f"{COMFY}/system_stats", timeout=8)
        if st != 200:
            st2, _ = _http_json("GET", f"{COMFY}/object_info", timeout=8)
            if st2 != 200 and st != 200:
                raise RuntimeError(
                    "ComfyUI is not running at http://127.0.0.1:8188. "
                    "Start the AIStack-ComfyUI scheduled task and try again."
                )
        if on_status:
            on_status("Generating the image with FLUX.1 schnell…")
        wf = apply_inputs(load_workflow(), prompt, width, height, steps, seed)
        client_id = str(uuid.uuid4())
        st, queued = _http_json(
            "POST",
            f"{COMFY}/prompt",
            data={"prompt": wf, "client_id": client_id},
            timeout=30,
        )
        if st != 200 or not isinstance(queued, dict) or not queued.get("prompt_id"):
            raise RuntimeError(f"ComfyUI rejected the workflow: {queued}")
        if queued.get("node_errors"):
            raise RuntimeError(f"ComfyUI node errors: {queued['node_errors']}")
        hist = _wait_history(queued["prompt_id"], timeout=300)
        outputs = hist.get("outputs") or {}
        images = []
        for node_out in outputs.values():
            if isinstance(node_out, dict) and node_out.get("images"):
                images.extend(node_out["images"])
        if not images:
            raise RuntimeError("ComfyUI finished but returned no image.")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_ " else "" for c in prompt)[:40].strip().replace(" ", "_") or "image"
        dest = OUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}_{safe}.png"
        _download_image(images[0], dest)
        elapsed = round(time.time() - t0, 2)
        vram_after = nvidia_mem()
        return {
            "path": dest,
            "prompt": prompt,
            "seed": seed,
            "width": width,
            "height": height,
            "steps": steps,
            "seconds": elapsed,
            "vram_before": vram_before,
            "vram_after": vram_after,
            "unloaded": unloaded,
        }
    finally:
        free_comfy(on_status)
