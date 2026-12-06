#!/bin/bash
# Krok 152 (na podzie): chat_cuda.py po Kroku 150 -- (1) pełna odpowiedź przy domyślnym limicie 1000, (2) --max-tokens 40 musi dać dopisek
# o ucięciu, (3) art. 999 KP musi dać dopisek o artykule spoza wyszukanych. Wynik: logs/truncation.log; znaczniki ALL_DONE / FAILED.
cd /workspace/work
export HF_HOME=/workspace/hf
mkdir -p logs "$HF_HOME"
tar xzf bundle.tgz --no-same-owner
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > logs/gpu.txt 2>&1
python -m pip install -q --break-system-packages -r requirements-common.txt -r requirements-cuda.txt > logs/pip.log 2>&1 || { echo "pip failed" > FAILED; exit 1; }
Q="Pracodawca wręczył mi wypowiedzenie umowy o pracę, a jestem akurat na zwolnieniu lekarskim (L4). Czy może mnie zwolnić w czasie choroby?"
{
  echo "=== 1: domyślny limit"; python scripts/chat_cuda.py --domain kadry_i_place --prompt "$Q" 2>&1
  echo "=== 2: --max-tokens 40"; python scripts/chat_cuda.py --domain kadry_i_place --max-tokens 40 --prompt "$Q" 2>&1
  echo "=== 3: art. 999"; python scripts/chat_cuda.py --domain kadry_i_place --prompt "Co mówi art. 999 Kodeksu pracy?" 2>&1
} > logs/truncation.log 2>&1
[ "$(grep -c '^=== ' logs/truncation.log)" = 3 ] || { echo "nie wszystkie przebiegi" > FAILED; exit 1; }
grep -q "Traceback" logs/truncation.log && { echo "traceback" > FAILED; exit 1; }
touch ALL_DONE
