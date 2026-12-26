#!/usr/bin/env python3
"""Optimized mobile-friendly Web UI for OpenMOSS MOSS-Image-SFT on Google Colab L4.

Optimizations:
1. 8-step DMD Turbo LoRA (lodestones/MOSS-Image-SFT-8-steps-dmd, lora_latest.safetensors)
   with instant 0ms toggle between Turbo (8 steps, no CFG) and Quality (standard SFT).
2. 4-bit NF4 quantization for the Qwen3.5-9B text encoder (~5.5 GB VRAM) so the entire
   pipeline (TE + BF16 5B DiT + FP32 VAE ≈ 16.5 GB) stays 100% resident on the 22.5 GB L4 GPU
   with zero CPU<->GPU offloading delay.
"""

import gc
import json
import os
import random
import sys
import threading
import time
import traceback
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/content/inductor_cache")

import torch
import torch.nn as nn
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field
from safetensors.torch import load_file
from transformers import AutoModel, BitsAndBytesConfig

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

MOSS_REPO = Path("/content/MOSS-Image")
if str(MOSS_REPO) not in sys.path:
    sys.path.insert(0, str(MOSS_REPO))

from inference_runtime import (  # noqa: E402
    configure_pipeline,
    generate_with_progress,
    load_pipeline,
    set_scheduler,
)

MODEL_DIR = os.environ.get("MOSS_MODEL_DIR", "/content/models/MOSS-Image-SFT")
DMD_LORA_PATH = os.environ.get("MOSS_DMD_LORA", "/content/models/dmd/lora_latest.safetensors")
OUTPUT_DIR = Path("/content/moss_outputs")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = OUTPUT_DIR / "history.json"

app = FastAPI(title="MOSS-Image Studio Turbo")

state_lock = threading.Lock()
gen_lock = threading.Lock()
pipe = None
model_status = "loading"  # loading | ready | error
model_error = ""
dmd_loaded = False
resident_mode = "gpu"
jobs: dict[str, dict] = {}
history: list[dict] = []

if HISTORY_FILE.exists():
    try:
        history = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
    except Exception:
        history = []


def save_history():
    try:
        HISTORY_FILE.write_text(json.dumps(history[:50], ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


class LoRALinear(nn.Module):
    """Unmerged Kohya LoRA wrapper compatible with BF16/FP8 base layers and torch.compile (no recompile)."""

    strength_t: torch.Tensor = torch.tensor(0.7, dtype=torch.bfloat16)

    @classmethod
    def set_strength(cls, val: float):
        if torch.cuda.is_available() and cls.strength_t.device.type != "cuda":
            cls.strength_t = cls.strength_t.to("cuda")
        cls.strength_t.fill_(float(val))

    def __init__(self, base: nn.Linear, down: torch.Tensor, up: torch.Tensor, alpha: float):
        super().__init__()
        self.base = base
        dev = base.weight.device
        if dev.type == "cuda" and LoRALinear.strength_t.device.type != "cuda":
            LoRALinear.strength_t = LoRALinear.strength_t.to(dev)
        self.register_buffer("down", down.to(device=dev, dtype=torch.bfloat16), persistent=False)
        self.register_buffer("up", up.to(device=dev, dtype=torch.bfloat16), persistent=False)
        self.scale = float(alpha) / float(down.shape[0])

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        y = self.base(x)
        return y + F.linear(F.linear(x, self.down), self.up) * (self.scale * LoRALinear.strength_t)


def apply_kohya_lora(model: nn.Module, lora_path: str, prefix: str = "diffusion_model.") -> int:
    state = load_file(lora_path)
    modules = sorted(
        {k[len(prefix) : -len(".lora_down.weight")] for k in state if k.endswith(".lora_down.weight")}
    )
    for name in modules:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        base = getattr(parent, child)
        if not isinstance(base, nn.Linear):
            raise TypeError(f"{name} is {type(base).__name__}, expected nn.Linear")
        key = prefix + name
        setattr(
            parent,
            child,
            LoRALinear(
                base,
                state[f"{key}.lora_down.weight"],
                state[f"{key}.lora_up.weight"],
                float(state[f"{key}.alpha"]),
            ),
        )
    del state
    return len(modules)


png_events: dict[str, threading.Event] = {}


def load_model_worker():
    global pipe, model_status, model_error, dmd_loaded, resident_mode
    try:
        t0 = time.time()
        print(f"[MOSS Turbo] Loading pipeline from {MODEL_DIR}...", flush=True)

        use_resident = False
        if torch.cuda.is_available():
            try:
                import diffusers

                print("[MOSS Turbo] Loading Qwen3.5-9B text_encoder directly in 4-bit NF4 on CUDA...", flush=True)
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                    bnb_4bit_use_double_quant=True,
                )
                te_4bit = AutoModel.from_pretrained(
                    MODEL_DIR,
                    subfolder="text_encoder",
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    local_files_only=True,
                ).eval()
                loaded = diffusers.DiffusionPipeline.from_pretrained(
                    MODEL_DIR,
                    custom_pipeline="pipeline_moss_image",
                    trust_remote_code=True,
                    local_files_only=True,
                    text_encoder=None,
                    torch_dtype={"default": torch.bfloat16, "vae": torch.float32},
                )
                loaded.text_encoder = te_4bit
                loaded.transformer.to("cuda", dtype=torch.bfloat16)
                loaded.vae.to("cuda", dtype=torch.float32)
                use_resident = True
                resident_mode = "gpu-resident (TE-4bit + DiT-BF16)"
            except Exception as qexc:
                print(f"[MOSS Turbo] 4-bit resident load failed ({qexc}), falling back to CPU offload...", flush=True)
                gc.collect()
                torch.cuda.empty_cache()
                loaded = load_pipeline(MODEL_DIR, local_files_only=True)
                configure_pipeline(loaded, offload="model", compile_transformer=False)
                resident_mode = "cpu-offload (BF16)"
        else:
            loaded = load_pipeline(MODEL_DIR, local_files_only=True)
            configure_pipeline(loaded, offload="none", compile_transformer=False)

        # Quantize DiT transformer blocks to SM89 FP8 dynamic-activation/weight (1.94x TensorCore speedup!)
        fp8_enabled = False
        if use_resident and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(0)
            if (major, minor) >= (8, 9):
                try:
                    from torchao.quantization import (
                        Float8DynamicActivationFloat8WeightConfig,
                        quantize_,
                    )

                    print("[MOSS Turbo] Quantizing 42 DiT blocks to SM89 FP8 TensorCores...", flush=True)
                    quantize_(loaded.transformer.layers, Float8DynamicActivationFloat8WeightConfig())
                    fp8_enabled = True
                    resident_mode = "L4 FP8 TensorCore + Compile"
                    gc.collect()
                    torch.cuda.empty_cache()
                    print(
                        f"[MOSS Turbo] FP8 quantized! VRAM allocated: "
                        f"{torch.cuda.memory_allocated(0) / 1024**3:.2f} GiB",
                        flush=True,
                    )
                except Exception as fp8_exc:
                    print(f"[MOSS Turbo] FP8 quantization skipped ({fp8_exc})", flush=True)

        if os.path.isfile(DMD_LORA_PATH):
            print(f"[MOSS Turbo] Applying 8-step DMD LoRA from {DMD_LORA_PATH}...", flush=True)
            n_layers = apply_kohya_lora(loaded.transformer, DMD_LORA_PATH)
            if use_resident:
                loaded.transformer.to("cuda")
            dmd_loaded = True
            print(f"[MOSS Turbo] DMD LoRA attached to {n_layers} layers!", flush=True)

        # Compile DiT blocks with torch.compile for fused FP8 TensorCore kernels
        if use_resident and torch.cuda.is_available():
            try:
                print("[MOSS Turbo] Compiling DiT blocks with torch.compile(dynamic=True)...", flush=True)
                for block in loaded.transformer.layers:
                    block.compile(backend="inductor", dynamic=True, mode="default")
                # 1-step warmup at 1024x1024 so the user's first image is immediately fast!
                print("[MOSS Turbo] Running 1-step warmup to pre-compile kernels...", flush=True)
                tw = time.time()
                LoRALinear.set_strength(0.7 if dmd_loaded else 0.0)
                set_scheduler(loaded, 5.0)
                _ = loaded(
                    prompt="warmup",
                    negative_prompt="",
                    height=1024,
                    width=1024,
                    num_inference_steps=1,
                    guidance_scale=1.0,
                    num_images_per_prompt=1,
                    max_sequence_length=256,
                    uncond_skip_layers=(),
                    generator=torch.Generator("cpu").manual_seed(0),
                )
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                print(f"[MOSS Turbo] Warmup compiled in {time.time() - tw:.1f}s!", flush=True)
            except Exception as cexc:
                print(f"[MOSS Turbo] Compile warmup warning ({cexc})", flush=True)

        if torch.cuda.is_available():
            print(
                f"[MOSS Turbo] Final VRAM allocated: {torch.cuda.memory_allocated(0) / 1024**3:.2f} GiB",
                flush=True,
            )

        with state_lock:
            pipe = loaded
            model_status = "ready"
            model_error = ""
        print(f"[MOSS Turbo] Ready in {time.time() - t0:.1f}s ({resident_mode})!", flush=True)
    except Exception as exc:
        traceback.print_exc()
        with state_lock:
            model_status = "error"
            model_error = str(exc)


def save_image_fast(img, stem: str):
    """Save lightweight WebP preview & thumbnail synchronously (~80ms), and lossless PNG asynchronously."""
    im_rgb = img.convert("RGB")
    preview_name = f"{stem}_preview.webp"
    thumb_name = f"{stem}_thumb.webp"
    png_name = f"{stem}.png"

    im_rgb.save(OUTPUT_DIR / preview_name, format="WEBP", quality=95, method=4)
    thumb = im_rgb.copy()
    thumb.thumbnail((400, 400))
    thumb.save(OUTPUT_DIR / thumb_name, format="WEBP", quality=85, method=4)

    ev = threading.Event()
    png_events[png_name] = ev

    def _bg_png():
        try:
            im_rgb.save(OUTPUT_DIR / png_name, format="PNG", compress_level=3)
        finally:
            ev.set()

    threading.Thread(target=_bg_png, daemon=True).start()
    return png_name, preview_name, thumb_name


def ensure_webp_variants(png_path: Path):
    """Create lightweight WebP preview (~150KB) and thumbnail (~15KB) for existing PNGs."""
    from PIL import Image

    stem = png_path.stem
    preview_path = OUTPUT_DIR / f"{stem}_preview.webp"
    thumb_path = OUTPUT_DIR / f"{stem}_thumb.webp"
    if preview_path.is_file() and thumb_path.is_file():
        return preview_path.name, thumb_path.name
    with Image.open(png_path) as im:
        im_rgb = im.convert("RGB")
        if not preview_path.is_file():
            im_rgb.save(preview_path, format="WEBP", quality=86, method=4)
        if not thumb_path.is_file():
            thumb = im_rgb.copy()
            thumb.thumbnail((320, 320))
            thumb.save(thumb_path, format="WEBP", quality=78, method=4)
    return preview_path.name, thumb_path.name


def backfill_history_variants():
    changed = False
    for item in history:
        fn = item.get("filename")
        if not fn:
            continue
        p = OUTPUT_DIR / Path(fn).name
        if p.is_file() and (not item.get("preview_url") or not item.get("thumb_url")):
            try:
                prev_name, thumb_name = ensure_webp_variants(p)
                item["preview_url"] = f"/outputs/{prev_name}"
                item["thumb_url"] = f"/outputs/{thumb_name}"
                changed = True
            except Exception:
                pass
    if changed:
        save_history()


@app.on_event("startup")
def on_startup():
    threading.Thread(target=backfill_history_variants, daemon=True).start()
    threading.Thread(target=load_model_worker, daemon=True).start()


class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=12000)
    negative_prompt: str = ""
    mode: str = Field("turbo", pattern="^(lightning|turbo|quality)$")
    width: int = Field(1024, ge=512, le=2048)
    height: int = Field(1024, ge=512, le=2048)
    steps: int = Field(8, ge=4, le=60)
    cfg: float = Field(1.0, ge=1.0, le=12.0)
    shift: float = Field(5.0, ge=1.0, le=12.0)
    lora_strength: float = Field(0.7, ge=0.0, le=1.5)
    seed: int = -1
    skip_layer_22: bool = False


def _run_generation(job_id: str, req: GenerateRequest):
    with gen_lock:
        t0 = time.time()
        actual_seed = req.seed if req.seed >= 0 else random.randint(0, 2**32 - 1)
        w = max(512, (req.width // 16) * 16)
        h = max(512, (req.height // 16) * 16)

        use_turbo = req.mode in ("lightning", "turbo") and dmd_loaded
        steps = req.steps
        cfg = 1.0 if use_turbo else req.cfg
        uncond_skip = () if use_turbo else ((22,) if req.skip_layer_22 else ())
        LoRALinear.set_strength(req.lora_strength if use_turbo else 0.0)

        with state_lock:
            jobs[job_id].update(
                {
                    "status": "running",
                    "stage": "准备中...",
                    "step": 0,
                    "total_steps": steps,
                    "seed": actual_seed,
                    "width": w,
                    "height": h,
                    "mode": req.mode if use_turbo else "quality",
                    "started_at": t0,
                }
            )

        try:
            with state_lock:
                active_pipe = pipe
                st = model_status
            if st != "ready" or active_pipe is None:
                raise RuntimeError("模型尚未加载完成，请稍候再试。")

            set_scheduler(active_pipe, req.shift)

            def report_stage(stage: str):
                stage_map = {
                    "encode": "编码提示词...",
                    "denoise": "FP8 极速去噪..." if use_turbo else "FP8 精绘去噪...",
                    "decode": "FLUX.2 VAE 高清解码...",
                }
                with state_lock:
                    jobs[job_id]["stage"] = stage_map.get(stage, stage)

            def report_step(_pipe, index, _timestep, _kwargs):
                with state_lock:
                    jobs[job_id]["step"] = int(index) + 1
                    jobs[job_id]["stage"] = f"FP8 去噪 ({int(index) + 1}/{steps} 步)..."

            result = generate_with_progress(
                active_pipe,
                report_stage,
                report_step,
                prompt=req.prompt.strip(),
                negative_prompt="" if use_turbo else req.negative_prompt.strip(),
                height=h,
                width=w,
                num_inference_steps=steps,
                guidance_scale=cfg,
                num_images_per_prompt=1,
                max_sequence_length=4096,
                uncond_skip_layers=uncond_skip,
                generator=torch.Generator("cpu").manual_seed(actual_seed),
            )
            img = result.images[0]
            stem = f"moss_{int(time.time())}_{job_id[:6]}"
            filename, prev_name, thumb_name = save_image_fast(img, stem)

            elapsed = round(time.time() - t0, 1)
            entry = {
                "id": job_id,
                "filename": filename,
                "image_url": f"/outputs/{filename}",
                "preview_url": f"/outputs/{prev_name}",
                "thumb_url": f"/outputs/{thumb_name}",
                "prompt": req.prompt.strip(),
                "negative_prompt": req.negative_prompt.strip(),
                "mode": req.mode if use_turbo else "quality",
                "width": w,
                "height": h,
                "steps": steps,
                "cfg": cfg,
                "shift": req.shift,
                "seed": actual_seed,
                "elapsed_s": elapsed,
                "created_at": int(time.time()),
            }
            with state_lock:
                jobs[job_id].update(
                    {
                        "status": "done",
                        "stage": f"完成！耗时 {elapsed}s",
                        "step": steps,
                        "elapsed_s": elapsed,
                        "image_url": entry["image_url"],
                        "preview_url": entry["preview_url"],
                        "thumb_url": entry["thumb_url"],
                        "filename": filename,
                    }
                )
                history.insert(0, entry)
                save_history()
        except torch.cuda.OutOfMemoryError:
            gc.collect()
            torch.cuda.empty_cache()
            with state_lock:
                jobs[job_id].update(
                    {
                        "status": "error",
                        "stage": "显存不足 (OOM)",
                        "error": "显存不足，请降低分辨率（例如 1024×1024）后重试。",
                    }
                )
        except Exception as exc:
            traceback.print_exc()
            with state_lock:
                jobs[job_id].update(
                    {
                        "status": "error",
                        "stage": "生成失败",
                        "error": str(exc),
                    }
                )
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


@app.get("/api/status")
def api_status():
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_total = (
        round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1)
        if torch.cuda.is_available()
        else 0
    )
    vram_used = round(torch.cuda.memory_allocated(0) / 1024**3, 1) if torch.cuda.is_available() else 0
    with state_lock:
        active_job = next((j for j in jobs.values() if j["status"] in ("queued", "running")), None)
        return {
            "model_status": model_status,
            "model_error": model_error,
            "model_name": "MOSS-Image-SFT + 8步加速",
            "dmd_loaded": dmd_loaded,
            "resident_mode": resident_mode,
            "gpu_name": gpu_name,
            "vram_used_gb": vram_used,
            "vram_total_gb": vram_total,
            "busy": active_job is not None,
            "active_job_id": active_job["id"] if active_job else None,
        }


@app.post("/api/generate")
def api_generate(req: GenerateRequest):
    with state_lock:
        if model_status == "error":
            raise HTTPException(status_code=500, detail=f"模型加载失败: {model_error}")
        if model_status != "ready":
            raise HTTPException(status_code=503, detail="模型正在加载到 L4 显存中，请稍等十几秒再点生成。")
        job_id = uuid4().hex[:12]
        jobs[job_id] = {
            "id": job_id,
            "status": "queued",
            "stage": "排队中...",
            "step": 0,
            "total_steps": req.steps,
            "elapsed_s": 0.0,
            "image_url": None,
            "error": None,
            "created_at": time.time(),
        }
    threading.Thread(target=_run_generation, args=(job_id, req), daemon=True).start()
    return {"job_id": job_id}


@app.get("/api/job/{job_id}")
def api_job(job_id: str):
    with state_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="任务不存在")
        data = dict(job)
        if data["status"] == "running" and "started_at" in data:
            data["elapsed_s"] = round(time.time() - data["started_at"], 1)
        return data


@app.get("/api/history")
def api_history():
    with state_lock:
        return {"items": history[:30]}


def _unlink_item_files(item: dict):
    for key in ("filename",):
        fn = item.get(key)
        if fn:
            stem = Path(fn).stem
            for cand in (f"{stem}.png", f"{stem}_preview.webp", f"{stem}_thumb.webp"):
                try:
                    (OUTPUT_DIR / cand).unlink(missing_ok=True)
                except Exception:
                    pass


@app.delete("/api/history")
def api_clear_history():
    with state_lock:
        for item in list(history):
            _unlink_item_files(item)
        history.clear()
        save_history()
    # Also clean any stray image files in OUTPUT_DIR
    for p in OUTPUT_DIR.iterdir():
        if p.suffix.lower() in (".png", ".webp"):
            try:
                p.unlink(missing_ok=True)
            except Exception:
                pass
    return {"ok": True, "deleted": "all"}


@app.delete("/api/history/{item_id}")
def api_delete_history_item(item_id: str):
    with state_lock:
        idx = next((i for i, it in enumerate(history) if it.get("id") == item_id), None)
        if idx is None:
            raise HTTPException(status_code=404, detail="图片记录不存在")
        removed = history.pop(idx)
        _unlink_item_files(removed)
        save_history()
    return {"ok": True, "deleted": item_id}


@app.get("/outputs/{filename}")
def get_output(filename: str):
    safe = Path(filename).name
    ev = png_events.get(safe)
    if ev is not None:
        ev.wait(timeout=10.0)
    path = OUTPUT_DIR / safe
    if not path.is_file():
        raise HTTPException(status_code=404, detail="图片不存在")
    media = "image/webp" if safe.endswith(".webp") else "image/png"
    return FileResponse(
        path,
        media_type=media,
        headers={"Cache-Control": "public, max-age=86400, immutable"},
    )


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0, viewport-fit=cover" />
<title>MOSS-Image Studio · L4 Turbo</title>
<style>
  :root {
    --bg: #0b0d12;
    --card: #141821;
    --card-2: #1b2030;
    --border: rgba(255,255,255,0.08);
    --text: #eef1f7;
    --muted: #8b95a7;
    --accent: #6c8cff;
    --accent-2: #8b5cf6;
    --ok: #22c55e;
    --warn: #f59e0b;
    --err: #ef4444;
    --radius: 16px;
  }
  * { box-sizing: border-box; -webkit-tap-highlight-color: transparent; }
  body {
    margin: 0;
    background: radial-gradient(circle at 20% 0%, #171d31 0%, var(--bg) 48%);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Text", "PingFang SC", "Segoe UI", sans-serif;
    min-height: 100dvh;
    padding: 14px 14px calc(24px + env(safe-area-inset-bottom));
  }
  .wrap { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 14px; }
  header {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 4px 2px;
  }
  .brand { display: flex; align-items: center; gap: 10px; }
  .logo {
    width: 36px; height: 36px; border-radius: 11px;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    display: grid; place-items: center; font-weight: 800; font-size: 17px; color: #fff;
    box-shadow: 0 6px 20px rgba(108,140,255,0.35);
  }
  .brand h1 { margin: 0; font-size: 18px; letter-spacing: -0.02em; }
  .brand p { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
  .pill {
    display: inline-flex; align-items: center; gap: 7px;
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 500;
    background: var(--card); border: 1px solid var(--border); color: var(--text);
  }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--warn); }
  .dot.ready { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
  .dot.error { background: var(--err); }

  .card {
    background: rgba(20, 24, 33, 0.9);
    backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 14px;
  }
  label.title { display: block; font-size: 13px; font-weight: 600; color: #cfd6e4; margin-bottom: 8px; }
  textarea, input[type="text"], input[type="number"] {
    width: 100%; border-radius: 12px; border: 1px solid var(--border);
    background: var(--card-2); color: var(--text);
    padding: 12px; font-size: 16px; line-height: 1.5; outline: none; font-family: inherit;
    transition: border-color 0.15s;
  }
  textarea:focus, input:focus { border-color: var(--accent); }
  textarea { min-height: 100px; resize: vertical; }

  .mode-switch {
    display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-bottom: 14px;
  }
  .mode-btn {
    padding: 10px 10px; border-radius: 12px; border: 1px solid var(--border);
    background: var(--card-2); color: var(--muted); cursor: pointer; text-align: left;
    transition: all 0.15s;
  }
  .mode-btn strong { display: block; color: var(--text); font-size: 14px; margin-bottom: 2px; }
  .mode-btn span { font-size: 11px; }
  .mode-btn.active {
    border-color: var(--accent);
    background: linear-gradient(135deg, rgba(108,140,255,0.22), rgba(139,92,246,0.16));
    color: #dbe4ff;
  }

  .chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .chip {
    border: 1px solid var(--border); background: var(--card-2); color: #cfd6e4;
    padding: 6px 11px; border-radius: 999px; font-size: 12px; cursor: pointer;
    transition: all 0.15s;
  }
  .chip:hover { background: rgba(108, 140, 255, 0.18); border-color: var(--accent); color: #fff; }

  .section-row { margin-top: 14px; }
  .ratio-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(92px, 1fr)); gap: 8px; }
  .ratio-btn {
    padding: 9px 6px; border-radius: 11px; border: 1px solid var(--border);
    background: var(--card-2); color: var(--muted); font-size: 12px; cursor: pointer;
    text-align: center; transition: all 0.15s;
  }
  .ratio-btn strong { display: block; color: var(--text); font-size: 13px; margin-bottom: 2px; }
  .ratio-btn.active { border-color: var(--accent); background: rgba(108, 140, 255, 0.16); color: #dce4ff; }

  details { margin-top: 14px; }
  summary {
    cursor: pointer; font-size: 13px; font-weight: 600; color: var(--muted);
    list-style: none; display: flex; align-items: center; justify-content: space-between;
    padding: 6px 2px;
  }
  summary::-webkit-details-marker { display: none; }
  .adv-grid { display: grid; grid-template-columns: repeat(2, 1fr); gap: 12px; margin-top: 10px; }
  @media (max-width: 520px) { .adv-grid { grid-template-columns: 1fr; } }
  .field label { display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 6px; }
  .field label span { color: var(--text); font-weight: 600; }
  input[type="range"] { width: 100%; accent-color: var(--accent); }
  .toggle-row {
    display: flex; align-items: center; justify-content: space-between;
    padding: 10px 12px; background: var(--card-2); border-radius: 11px; border: 1px solid var(--border);
    font-size: 13px; grid-column: 1 / -1;
  }
  .toggle-row input { width: 18px; height: 18px; accent-color: var(--accent); }

  .gen-btn {
    margin-top: 14px; width: 100%; border: none; border-radius: 13px;
    padding: 14px 18px; font-size: 16px; font-weight: 700; color: #fff; cursor: pointer;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    box-shadow: 0 8px 24px rgba(108, 140, 255, 0.35);
    transition: transform 0.1s, opacity 0.15s;
  }
  .gen-btn:active { transform: scale(0.99); }
  .gen-btn:disabled { opacity: 0.55; cursor: not-allowed; }

  .progress-box { margin-top: 12px; display: none; }
  .progress-box.show { display: block; }
  .progress-meta { display: flex; justify-content: space-between; font-size: 12px; color: #cfd6e4; margin-bottom: 6px; }
  .bar-bg { height: 8px; border-radius: 999px; background: var(--card-2); overflow: hidden; }
  .bar-fill {
    height: 100%; width: 0%; border-radius: 999px;
    background: linear-gradient(90deg, var(--accent), var(--accent-2));
    transition: width 0.25s ease;
  }
  .err-msg {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: rgba(239, 68, 68, 0.14); border: 1px solid rgba(239, 68, 68, 0.35);
    color: #fca5a5; font-size: 13px; display: none;
  }
  .err-msg.show { display: block; }

  .result-card { display: none; }
  .result-card.show { display: block; }
  .result-img-wrap {
    position: relative;
    width: 100%; border-radius: 12px; overflow: hidden; background: #07090d;
    border: 1px solid var(--border); display: flex; justify-content: center; cursor: zoom-in;
  }
  .result-img-wrap img { width: 100%; height: auto; display: block; max-height: 75vh; object-fit: contain; }
  .zoom-badge {
    position: absolute; right: 10px; bottom: 10px; pointer-events: none;
    background: rgba(11, 13, 18, 0.78); backdrop-filter: blur(8px);
    color: #eef1f7; border: 1px solid rgba(255,255,255,0.16);
    border-radius: 999px; padding: 5px 10px; font-size: 12px; font-weight: 500;
  }
  .lightbox {
    position: fixed; inset: 0; z-index: 9999; display: none; flex-direction: column;
    background: rgba(5, 7, 11, 0.96); backdrop-filter: blur(10px);
    touch-action: none; user-select: none; -webkit-user-select: none;
  }
  .lightbox.open { display: flex; }
  .lb-top {
    display: flex; align-items: center; justify-content: space-between; gap: 10px;
    padding: calc(12px + env(safe-area-inset-top)) 14px 10px;
    background: linear-gradient(180deg, rgba(0,0,0,0.65), transparent);
    z-index: 2;
  }
  .lb-pill {
    font-size: 12px; padding: 5px 11px; border-radius: 999px;
    background: rgba(255,255,255,0.12); color: #eef1f7; border: 1px solid rgba(255,255,255,0.15);
  }
  .lb-pill.hd { background: rgba(34,197,94,0.22); border-color: rgba(34,197,94,0.45); color: #bbf7d0; }
  .lb-close {
    width: 36px; height: 36px; border-radius: 50%; border: 1px solid rgba(255,255,255,0.2);
    background: rgba(255,255,255,0.12); color: #fff; font-size: 18px; cursor: pointer;
    display: grid; place-items: center;
  }
  .lb-stage {
    flex: 1; overflow: hidden; position: relative;
    display: flex; align-items: center; justify-content: center;
    touch-action: none;
  }
  .lb-stage img {
    max-width: 100%; max-height: 100%; object-fit: contain;
    transform-origin: center center; will-change: transform;
    pointer-events: none;
  }
  .lb-bar {
    display: flex; align-items: center; justify-content: center; gap: 10px; flex-wrap: wrap;
    padding: 10px 14px calc(16px + env(safe-area-inset-bottom));
    background: linear-gradient(0deg, rgba(0,0,0,0.75), transparent);
    z-index: 2;
  }
  .lb-btn {
    padding: 9px 14px; border-radius: 999px; border: 1px solid rgba(255,255,255,0.18);
    background: rgba(255,255,255,0.12); color: #fff; font-size: 14px; font-weight: 600;
    text-decoration: none; cursor: pointer; min-width: 46px; text-align: center;
  }
  .lb-btn:active { background: rgba(108,140,255,0.35); }
  .result-actions { display: flex; gap: 10px; margin-top: 12px; flex-wrap: wrap; }
  .btn-sec {
    flex: 1; min-width: 100px; text-align: center; text-decoration: none;
    padding: 11px 12px; border-radius: 11px; border: 1px solid var(--border);
    background: var(--card-2); color: var(--text); font-size: 14px; font-weight: 600; cursor: pointer;
  }
  .btn-danger {
    border-color: rgba(239, 68, 68, 0.35);
    background: rgba(239, 68, 68, 0.14);
    color: #fca5a5;
  }
  .hist-header {
    display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: 8px;
  }
  .hist-header label.title { margin-bottom: 0; }
  .clear-btn {
    padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600; cursor: pointer;
    border: 1px solid rgba(239, 68, 68, 0.35); background: rgba(239, 68, 68, 0.14); color: #fca5a5;
  }
  .clear-btn:disabled { opacity: 0.4; cursor: not-allowed; }
  .result-meta { margin-top: 8px; font-size: 12px; color: var(--muted); }

  .hist-grid {
    display: grid; grid-template-columns: repeat(auto-fill, minmax(120px, 1fr)); gap: 10px; margin-top: 10px;
  }
  .hist-item {
    position: relative; border-radius: 11px; overflow: hidden; aspect-ratio: 1;
    border: 1px solid var(--border); background: var(--card-2); cursor: pointer;
  }
  .hist-item img { width: 100%; height: 100%; object-fit: cover; display: block; }
  .empty-hist { font-size: 13px; color: var(--muted); text-align: center; padding: 14px 0; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">
      <div class="logo">M</div>
      <div>
        <h1>MOSS-Image Studio ⚡</h1>
        <p id="gpuSub">NVIDIA L4 · 全显存常驻加速</p>
      </div>
    </div>
    <div class="pill">
      <span class="dot" id="statusDot"></span>
      <span id="statusText">连接服务器中...</span>
    </div>
  </header>

  <section class="card">
    <div class="mode-switch" id="modeSwitch">
      <button type="button" class="mode-btn" data-mode="lightning">
        <strong>⚡⚡ 闪电 (5步)</strong>
        <span>FP8 超快草图</span>
      </button>
      <button type="button" class="mode-btn active" data-mode="turbo">
        <strong>⚡ 极速 (8步)</strong>
        <span>FP8 兼顾速度画质</span>
      </button>
      <button type="button" class="mode-btn" data-mode="quality">
        <strong>🎨 精绘 (25步)</strong>
        <span>FP8 原版极致细节</span>
      </button>
    </div>

    <label class="title" for="prompt">提示词（支持中英文、长描述或 JSON 布局）</label>
    <textarea id="prompt" placeholder="描述你想生成的画面，写得越详细效果越好（包括光影、服装、场景、画面中的中英文文字）..."></textarea>

    <div class="chips" id="presetChips">
      <button type="button" class="chip" data-p="一张高级极简主义中国风咖啡馆海报，米白色宣纸质感背景，画面中央是一杯冒着热气的手冲咖啡水墨插画，上方居中大字黑色书法体写着“偷得浮生半日闲”，下方小字排布“手冲咖啡 · 每日限定”，构图平衡，高清印刷质感">☕ 中文海报</button>
      <button type="button" class="chip" data-p="电影级胶片人像，雨夜东京新宿街头，一位撑着透明雨伞的年轻女子回眸微笑，温暖的霓虹灯光在雨滴和湿润路面上反射出柔和散景，35mm镜头，浅景深，自然皮肤纹理，真实摄影质感">🎬 雨夜人像</button>
      <button type="button" class="chip" data-p="精美的日系新海诚风格二次元插画，黄昏时分的海岸电车站，橙紫色的火烧云倒映在平静海面，铁道旁随风摇曳的野花，站牌上清晰写着“海风站”，光影通透细腻">✨ 日系二次元</button>
      <button type="button" class="chip" data-p="赛博朋克未来都市夜景，巨大的全息霓虹招牌上用醒目中文发光字体写着“夜城拉面 24H”，雨后湿滑的街道倒映着青蓝与品红灯光，极致细节，8K建筑摄影">🌃 赛博街景</button>
    </div>

    <div class="section-row">
      <label class="title">画面比例</label>
      <div class="ratio-grid" id="ratioGrid">
        <button type="button" class="ratio-btn active" data-w="1024" data-h="1024"><strong>1:1 方形</strong>1024×1024</button>
        <button type="button" class="ratio-btn" data-w="896" data-h="1152"><strong>3:4 竖图</strong>896×1152</button>
        <button type="button" class="ratio-btn" data-w="1152" data-h="896"><strong>4:3 横图</strong>1152×896</button>
        <button type="button" class="ratio-btn" data-w="768" data-h="1344"><strong>9:16 壁纸</strong>768×1344</button>
        <button type="button" class="ratio-btn" data-w="1344" data-h="768"><strong>16:9 宽屏</strong>1344×768</button>
      </div>
    </div>

    <details>
      <summary><span>高级参数（步数 / LoRA 强度 / CFG / 种子）</span><span>▾</span></summary>
      <div class="adv-grid">
        <div class="field">
          <label>推理步数 Steps <span id="stepsVal">8</span></label>
          <input type="range" id="steps" min="4" max="50" step="1" value="8" />
        </div>
        <div class="field">
          <label>8 步加速 LoRA 强度 <span id="loraVal">0.70</span></label>
          <input type="range" id="loraStrength" min="0.3" max="1.2" step="0.05" value="0.7" />
        </div>
        <div class="field">
          <label>引导系数 CFG（仅精绘模式生效） <span id="cfgVal">3.0</span></label>
          <input type="range" id="cfg" min="1.0" max="8.0" step="0.5" value="3.0" />
        </div>
        <div class="field">
          <label>Shift 偏移 <span id="shiftVal">5.0</span></label>
          <input type="range" id="shift" min="1.0" max="10.0" step="0.5" value="5.0" />
        </div>
        <div class="field">
          <label>随机种子 Seed（-1 为随机）</label>
          <input type="number" id="seed" value="-1" />
        </div>
        <div class="field">
          <label>负向词（仅精绘模式）</label>
          <input type="text" id="negPrompt" placeholder="可选，如 blurry, watermark" />
        </div>
        <div class="toggle-row">
          <span>精绘模式开启 SLG 第 22 层跳层</span>
          <input type="checkbox" id="slg22" checked />
        </div>
      </div>
    </details>

    <button class="gen-btn" id="genBtn">⚡ 开始极速生成</button>

    <div class="progress-box" id="progressBox">
      <div class="progress-meta">
        <span id="stageText">准备中...</span>
        <span id="timeText">0.0s</span>
      </div>
      <div class="bar-bg"><div class="bar-fill" id="barFill"></div></div>
    </div>
    <div class="err-msg" id="errMsg"></div>
  </section>

  <section class="card result-card" id="resultCard">
    <label class="title">生成结果（点击图片全屏放大看超清原图）</label>
    <div class="result-img-wrap" id="resultImgWrap">
      <img id="resultImg" src="" alt="Generated Image" />
      <span class="zoom-badge">🔍 点击放大 · 超清原图</span>
    </div>
    <div class="result-meta" id="resultMeta"></div>
    <div class="result-actions">
      <button type="button" class="btn-sec" id="openZoomBtn">🔍 放大看原图</button>
      <a class="btn-sec" id="downloadBtn" href="#" download>⬇️ 保存原图</a>
      <button type="button" class="btn-sec" id="reuseSeedBtn">🎲 锁定种子</button>
      <button type="button" class="btn-sec btn-danger" id="deleteOneBtn">🗑️ 删除</button>
    </div>
  </section>

  <section class="card">
    <div class="hist-header">
      <label class="title">历史作品（点击查看与复用）</label>
      <button type="button" class="clear-btn" id="clearAllBtn">🗑️ 清空全部</button>
    </div>
    <div class="hist-grid" id="histGrid"></div>
    <div class="empty-hist" id="emptyHist">还没有生成记录，输入提示词试试看吧！</div>
  </section>
</div>

<div class="lightbox" id="lightbox">
  <div class="lb-top">
    <span class="lb-pill" id="lbQuality">加载无损原图中...</span>
    <button type="button" class="lb-close" id="lbClose" aria-label="关闭">✕</button>
  </div>
  <div class="lb-stage" id="lbStage">
    <img id="lbImg" src="" alt="Full HD Preview" />
  </div>
  <div class="lb-bar">
    <button type="button" class="lb-btn" id="lbZoomOut">－</button>
    <button type="button" class="lb-btn" id="lbZoomReset">100%</button>
    <button type="button" class="lb-btn" id="lbZoomIn">＋</button>
    <a class="lb-btn" id="lbDownload" href="#" download>⬇️ 原图</a>
  </div>
</div>

<script>
let selectedW = 1024, selectedH = 1024;
let selectedMode = 'turbo';
let currentSeed = -1;
let currentItemId = null;
let currentPreviewUrl = '';
let currentFullUrl = '';
let currentFilename = 'moss_image.png';
let isBusy = false;
let modelReady = false;

const $ = (id) => document.getElementById(id);

// --- Full-screen HD Lightbox (pinch, double-tap, drag, wheel) ---
let lbScale = 1, lbX = 0, lbY = 0;
let lbDragging = false, lbStartX = 0, lbStartY = 0;
let lbPinchDist = 0, lbPinchScale = 1, lbLastTap = 0;

function lbApply() {
  if (lbScale <= 1.01) { lbScale = 1; lbX = 0; lbY = 0; }
  $('lbImg').style.transform = `translate(${lbX}px, ${lbY}px) scale(${lbScale})`;
  $('lbZoomReset').textContent = Math.round(lbScale * 100) + '%';
}

function openLightbox() {
  if (!currentFullUrl) return;
  lbScale = 1; lbX = 0; lbY = 0; lbApply();
  $('lbImg').src = currentFullUrl;
  $('lbDownload').href = currentFullUrl;
  $('lbDownload').download = currentFilename;
  const pill = $('lbQuality');
  pill.className = 'lb-pill hd';
  pill.textContent = '✨ 超清无损原图 (PNG) · 双指/双击缩放';
  $('lightbox').classList.add('open');
  document.body.style.overflow = 'hidden';
}

function closeLightbox() {
  $('lightbox').classList.remove('open');
  document.body.style.overflow = '';
}

$('resultImgWrap').onclick = openLightbox;
$('openZoomBtn').onclick = openLightbox;
$('lbClose').onclick = closeLightbox;
$('lbZoomIn').onclick = () => { lbScale = Math.min(5, lbScale * 1.45); lbApply(); };
$('lbZoomOut').onclick = () => { lbScale = Math.max(1, lbScale / 1.45); lbApply(); };
$('lbZoomReset').onclick = () => { lbScale = 1; lbX = 0; lbY = 0; lbApply(); };

const lbStage = $('lbStage');
lbStage.addEventListener('wheel', (e) => {
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.18 : 0.85;
  lbScale = Math.min(5, Math.max(1, lbScale * factor));
  lbApply();
}, { passive: false });

lbStage.addEventListener('mousedown', (e) => {
  if (lbScale <= 1) return;
  lbDragging = true;
  lbStartX = e.clientX - lbX;
  lbStartY = e.clientY - lbY;
});
window.addEventListener('mousemove', (e) => {
  if (!lbDragging) return;
  lbX = e.clientX - lbStartX;
  lbY = e.clientY - lbStartY;
  lbApply();
});
window.addEventListener('mouseup', () => { lbDragging = false; });

lbStage.addEventListener('dblclick', () => {
  if (lbScale > 1.2) { lbScale = 1; lbX = 0; lbY = 0; }
  else { lbScale = 2.5; }
  lbApply();
});

lbStage.addEventListener('touchstart', (e) => {
  if (e.touches.length === 2) {
    lbDragging = false;
    const dx = e.touches[0].clientX - e.touches[1].clientX;
    const dy = e.touches[0].clientY - e.touches[1].clientY;
    lbPinchDist = Math.hypot(dx, dy);
    lbPinchScale = lbScale;
  } else if (e.touches.length === 1) {
    const now = Date.now();
    if (now - lbLastTap < 280) {
      if (lbScale > 1.2) { lbScale = 1; lbX = 0; lbY = 0; }
      else { lbScale = 2.5; }
      lbApply();
      lbLastTap = 0;
      return;
    }
    lbLastTap = now;
    if (lbScale > 1) {
      lbDragging = true;
      lbStartX = e.touches[0].clientX - lbX;
      lbStartY = e.touches[0].clientY - lbY;
    }
  }
}, { passive: true });

lbStage.addEventListener('touchmove', (e) => {
  if (e.touches.length === 2 && lbPinchDist > 0) {
    e.preventDefault();
    const dx = e.touches[0].clientX - e.touches[1].clientX;
    const dy = e.touches[0].clientY - e.touches[1].clientY;
    const dist = Math.hypot(dx, dy);
    lbScale = Math.min(5, Math.max(1, lbPinchScale * (dist / lbPinchDist)));
    lbApply();
  } else if (e.touches.length === 1 && lbDragging && lbScale > 1) {
    e.preventDefault();
    lbX = e.touches[0].clientX - lbStartX;
    lbY = e.touches[0].clientY - lbStartY;
    lbApply();
  }
}, { passive: false });

lbStage.addEventListener('touchend', () => {
  lbDragging = false;
  lbPinchDist = 0;
});

document.addEventListener('keydown', (e) => {
  if (e.key === 'Escape' && $('lightbox').classList.contains('open')) closeLightbox();
});

$('steps').oninput = () => $('stepsVal').textContent = $('steps').value;
$('loraStrength').oninput = () => $('loraVal').textContent = Number($('loraStrength').value).toFixed(2);
$('cfg').oninput = () => $('cfgVal').textContent = Number($('cfg').value).toFixed(1);
$('shift').oninput = () => $('shiftVal').textContent = Number($('shift').value).toFixed(1);

document.querySelectorAll('#modeSwitch .mode-btn').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#modeSwitch .mode-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedMode = btn.dataset.mode;
    if (selectedMode === 'lightning') {
      $('steps').value = 5; $('stepsVal').textContent = '5';
      $('genBtn').textContent = '⚡⚡ 开始闪电生成';
    } else if (selectedMode === 'turbo') {
      $('steps').value = 8; $('stepsVal').textContent = '8';
      $('genBtn').textContent = '⚡ 开始极速生成';
    } else {
      $('steps').value = 25; $('stepsVal').textContent = '25';
      $('genBtn').textContent = '🎨 开始精绘生成';
    }
  };
});

document.querySelectorAll('#presetChips .chip').forEach(btn => {
  btn.onclick = () => { $('prompt').value = btn.dataset.p; $('prompt').focus(); };
});

document.querySelectorAll('#ratioGrid .ratio-btn').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#ratioGrid .ratio-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    selectedW = Number(btn.dataset.w);
    selectedH = Number(btn.dataset.h);
  };
});

$('reuseSeedBtn').onclick = () => {
  if (currentSeed >= 0) {
    $('seed').value = currentSeed;
    alert('已将种子锁定为 ' + currentSeed);
  }
};

$('deleteOneBtn').onclick = async () => {
  if (!currentItemId) return;
  if (!confirm('确定删除当前这张图片吗？')) return;
  try {
    const r = await fetch('/api/history/' + encodeURIComponent(currentItemId), { method: 'DELETE' });
    if (r.ok) {
      $('resultCard').classList.remove('show');
      $('resultImg').src = '';
      currentItemId = null;
      await loadHistory();
    }
  } catch (e) {
    showError('删除失败：' + e.message);
  }
};

$('clearAllBtn').onclick = async () => {
  if (!confirm('确定清空服务器上的所有历史图片吗？清空后无法恢复。')) return;
  try {
    const r = await fetch('/api/history', { method: 'DELETE' });
    if (r.ok) {
      $('resultCard').classList.remove('show');
      $('resultImg').src = '';
      currentItemId = null;
      await loadHistory();
    }
  } catch (e) {
    showError('清空失败：' + e.message);
  }
};

function showError(msg) {
  const el = $('errMsg');
  if (!msg) { el.classList.remove('show'); el.textContent = ''; return; }
  el.textContent = msg;
  el.classList.add('show');
}

async function pollStatus() {
  try {
    const r = await fetch('/api/status');
    const d = await r.json();
    $('gpuSub').textContent = `${d.gpu_name} (${d.vram_used_gb}/${d.vram_total_gb} GB) · ${d.resident_mode || d.model_name}`;
    const dot = $('statusDot');
    dot.className = 'dot';
    if (d.model_status === 'ready') {
      modelReady = true;
      dot.classList.add('ready');
      $('statusText').textContent = d.busy ? 'L4 推理中...' : 'L4 极速就绪';
    } else if (d.model_status === 'loading') {
      modelReady = false;
      $('statusText').textContent = '加载加速模型中...';
    } else {
      modelReady = false;
      dot.classList.add('error');
      $('statusText').textContent = '加载失败';
      showError('模型加载出错：' + d.model_error);
    }
    if (!isBusy) $('genBtn').disabled = !modelReady;
  } catch (e) {
    $('statusText').textContent = '服务重启中...';
  }
}

function showResult(item) {
  $('resultCard').classList.add('show');
  currentPreviewUrl = item.image_url;
  currentFullUrl = item.image_url;
  currentFilename = item.filename || 'moss_image.png';
  $('resultImg').src = item.image_url;
  $('downloadBtn').href = item.image_url;
  $('downloadBtn').download = currentFilename;
  currentSeed = item.seed;
  currentItemId = item.id || null;
  $('deleteOneBtn').style.display = currentItemId ? '' : 'none';
  const tag = item.mode === 'lightning' ? '⚡⚡ 闪电' : item.mode === 'turbo' ? '⚡ 极速' : '🎨 精绘';
  $('resultMeta').textContent = `${tag} · ${item.width}×${item.height} · ${item.steps} 步 · Seed ${item.seed} · 耗时 ${item.elapsed_s}s · 无损 PNG`;
}

async function loadHistory() {
  try {
    const r = await fetch('/api/history');
    const d = await r.json();
    const items = d.items || [];
    const grid = $('histGrid');
    grid.innerHTML = '';
    $('emptyHist').style.display = items.length ? 'none' : 'block';
    $('clearAllBtn').disabled = items.length === 0;
    items.forEach(item => {
      const div = document.createElement('div');
      div.className = 'hist-item';
      const thumbUrl = item.thumb_url || item.preview_url || item.image_url;
      div.innerHTML = `<img src="${thumbUrl}" loading="lazy" decoding="async" alt="history" />`;
      div.onclick = () => {
        showResult(item);
        $('prompt').value = item.prompt;
        window.scrollTo({ top: $('resultCard').offsetTop - 16, behavior: 'smooth' });
      };
      grid.appendChild(div);
    });
  } catch (e) {}
}

$('genBtn').onclick = async () => {
  const prompt = $('prompt').value.trim();
  if (!prompt) { showError('请先输入提示词，或点上面预设示例试试！'); return; }
  showError('');
  isBusy = true;
  $('genBtn').disabled = true;
  $('genBtn').textContent = '正在生成中...';
  $('progressBox').classList.add('show');
  $('barFill').style.width = '8%';
  $('stageText').textContent = '提交任务...';
  $('timeText').textContent = '0.0s';

  try {
    const res = await fetch('/api/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        prompt,
        negative_prompt: $('negPrompt').value.trim(),
        mode: selectedMode,
        width: selectedW,
        height: selectedH,
        steps: Number($('steps').value),
        cfg: Number($('cfg').value),
        shift: Number($('shift').value),
        lora_strength: Number($('loraStrength').value),
        seed: Number($('seed').value),
        skip_layer_22: $('slg22').checked,
      }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || '提交失败');

    const jobId = data.job_id;
    while (true) {
      await new Promise(r => setTimeout(r, 600));
      const jr = await fetch('/api/job/' + jobId);
      const j = await jr.json();
      $('stageText').textContent = j.stage || '处理中...';
      $('timeText').textContent = (j.elapsed_s || 0).toFixed(1) + 's';
      const pct = j.total_steps ? Math.min(98, Math.max(10, Math.round((j.step / j.total_steps) * 90) + 8)) : 15;
      $('barFill').style.width = (j.status === 'done' ? 100 : pct) + '%';

      if (j.status === 'done') {
        showResult({
          id: j.id,
          image_url: j.image_url,
          preview_url: j.preview_url,
          thumb_url: j.thumb_url,
          filename: j.filename,
          mode: j.mode,
          width: j.width,
          height: j.height,
          steps: j.total_steps,
          seed: j.seed,
          elapsed_s: j.elapsed_s,
        });
        loadHistory();
        break;
      }
      if (j.status === 'error') {
        throw new Error(j.error || '生成失败');
      }
    }
  } catch (e) {
    showError(e.message);
  } finally {
    isBusy = false;
    $('genBtn').disabled = !modelReady;
    $('genBtn').textContent = selectedMode === 'lightning' ? '⚡⚡ 开始闪电生成' : selectedMode === 'turbo' ? '⚡ 开始极速生成' : '🎨 开始精绘生成';
  }
};

pollStatus();
loadHistory();
setInterval(pollStatus, 3000);
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index():
    override = Path("/content/index.html")
    if override.is_file():
        return override.read_text(encoding="utf-8")
    return HTML_PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
