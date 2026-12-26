#!/usr/bin/env bash
set -euo pipefail

BASE_URL="${1:-https://raw.githubusercontent.com/wxlabxr/moss-image-colab/main}"

echo "============================================================"
echo "  MOSS-Image Studio Turbo — Colab L4 一键部署脚本"
echo "============================================================"

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
else
  echo "[WARN] 未检测到 GPU，请确认 Colab 运行时已切换到 L4/A100 GPU！"
fi

echo "[1/6] 下载最新 Web 端代码 (moss_web.py & index.html)..."
curl -fsSL "${BASE_URL}/moss_web.py" -o /content/moss_web.py
curl -fsSL "${BASE_URL}/index.html" -o /content/index.html
chmod +x /content/moss_web.py

echo "[2/6] 准备 OpenMOSS/MOSS-Image 代码仓库..."
if [[ ! -d /content/MOSS-Image/.git ]]; then
  git clone --depth 1 https://github.com/OpenMOSS/MOSS-Image.git /content/MOSS-Image
else
  echo "  -> /content/MOSS-Image 已存在，跳过克隆"
fi

echo "[3/6] 安装推理与加速依赖（保持 Colab 原生 PyTorch/CUDA 不受破坏）..."
pip install -q -U \
  "diffusers>=0.38" \
  "transformers>=5.3" \
  "accelerate>=1.10" \
  "safetensors>=0.6" \
  "peft" \
  "bitsandbytes" \
  "fastapi" \
  "uvicorn" \
  "huggingface_hub" \
  "hf_transfer" \
  "Pillow>=10" \
  "sentencepiece" \
  "protobuf" \
  "einops"
pip install -q -U --no-deps torchao

echo "[4/6] 下载 MOSS-Image-SFT 模型与 8 步极速 DMD LoRA..."
mkdir -p /content/models/MOSS-Image-SFT /content/models/dmd
HF_HUB_ENABLE_HF_TRANSFER=1 python3 - <<'PY'
import os
from huggingface_hub import hf_hub_download, snapshot_download

def dl_all():
    print("  -> 下载 OpenMOSS-Team/MOSS-Image-SFT ...", flush=True)
    snapshot_download(
        repo_id="OpenMOSS-Team/MOSS-Image-SFT",
        local_dir="/content/models/MOSS-Image-SFT",
    )
    print("  -> 下载 lodestones/MOSS-Image-SFT-8-steps-dmd (lora_latest.safetensors) ...", flush=True)
    hf_hub_download(
        repo_id="lodestones/MOSS-Image-SFT-8-steps-dmd",
        filename="lora_latest.safetensors",
        local_dir="/content/models/dmd",
    )

try:
    dl_all()
except Exception as exc:
    print(f"[WARN] hf_transfer 下载遇到异常 ({exc})，切换标准下载重试...", flush=True)
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
    dl_all()
print("  -> 模型文件准备完成！", flush=True)
PY

echo "[5/6] 安装 Cloudflare Tunnel (cloudflared)..."
if ! command -v cloudflared >/dev/null 2>&1; then
  curl -fsSL https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
    -o /usr/local/bin/cloudflared
  chmod +x /usr/local/bin/cloudflared
fi

echo "[6/6] 启动 MOSS-Image 服务与公网隧道..."
pkill -f "/content/moss_web.py" 2>/dev/null || true
pkill -f "cloudflared tunnel --url http://127.0.0.1:8000" 2>/dev/null || true
sleep 1

: > /content/moss_web.log
: > /content/cloudflared.log

nohup python3 -u /content/moss_web.py > /content/moss_web.log 2>&1 < /dev/null &
SERVER_PID=$!

for i in $(seq 1 30); do
  if curl -sf http://127.0.0.1:8000/api/status >/dev/null 2>&1; then
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[ERROR] moss_web.py 启动失败，日志如下："
    cat /content/moss_web.log
    exit 1
  fi
  sleep 1
done

nohup cloudflared tunnel --url http://127.0.0.1:8000 --no-autoupdate > /content/cloudflared.log 2>&1 < /dev/null &
TUNNEL_PID=$!

PUBLIC_URL=""
for i in $(seq 1 30); do
  PUBLIC_URL=$(grep -oE 'https://[a-zA-Z0-9-]+\.trycloudflare\.com' /content/cloudflared.log | head -n 1 || true)
  if [[ -n "$PUBLIC_URL" ]]; then
    break
  fi
  sleep 1
done

echo ""
echo "============================================================"
if [[ -n "$PUBLIC_URL" ]]; then
  echo "  ✅ 网页公网访问链接（现在即可打开，等待模型加载完毕就能生图）："
  echo "  👉  $PUBLIC_URL"
else
  echo "  ⚠️ 暂未捕获到 trycloudflare 链接，请查看 /content/cloudflared.log"
fi
echo "============================================================"
echo ""
echo "正在后台加载模型（4-bit NF4 + FP8 TensorCore + torch.compile 预热）..."
echo "预计需要 2~3 分钟，下面实时输出加载日志："
echo "------------------------------------------------------------"

LAST_LINES=0
while true; do
  CUR_LINES=$(wc -l < /content/moss_web.log)
  if (( CUR_LINES > LAST_LINES )); then
    sed -n "$((LAST_LINES + 1)),${CUR_LINES}p" /content/moss_web.log
    LAST_LINES=$CUR_LINES
  fi

  STATUS=$(python3 - <<'PY' 2>/dev/null || echo "loading"
import json, urllib.request
try:
    with urllib.request.urlopen("http://127.0.0.1:8000/api/status", timeout=3) as r:
        d = json.loads(r.read().decode())
    print(d.get("model_status", "loading"))
except Exception:
    print("loading")
PY
)
  if [[ "$STATUS" == "ready" ]]; then
    echo "------------------------------------------------------------"
    echo "🎉 模型已全部加载并预热完成！立刻打开链接开始极速生图："
    echo "👉  ${PUBLIC_URL:-http://127.0.0.1:8000}"
    echo "（服务 PID=$SERVER_PID 与隧道 PID=$TUNNEL_PID 已在后台常驻运行）"
    break
  elif [[ "$STATUS" == "error" ]]; then
    echo "------------------------------------------------------------"
    echo "❌ 模型加载报错，请检查上方日志！"
    exit 1
  fi

  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "❌ 服务进程意外退出，请检查上方日志！"
    exit 1
  fi
  sleep 2
done
