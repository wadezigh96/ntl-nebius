#!/bin/bash
# NTL M2 v6 autonomous runner (Nebius H100) — fetched by cloud-init, runs detached.
exec > /opt/ntl/runner.log 2>&1
set -x
mkdir -p /kaggle/input/name-that-llm /kaggle/working /opt/ntl
export DEBIAN_FRONTEND=noninteractive
apt-get update -y || true
apt-get install -y python3-venv unzip curl || true
python3 -m venv /opt/ntl/venv
V=/opt/ntl/venv/bin
$V/pip install --no-cache-dir --upgrade pip
$V/pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu128
$V/pip install --no-cache-dir transformers peft bitsandbytes accelerate datasets pandas pyarrow scikit-learn numpy kaggle
curl -fsSL https://raw.githubusercontent.com/wadezigh96/ntl-nebius/main/train_qwen3_lora.py -o /opt/ntl/train_qwen3_lora.py
echo "2b3fb9a0cdd9568b66ae474888e5f154c64dd63843ded31655878260edf00581  /opt/ntl/train_qwen3_lora.py" | sha256sum -c - || { echo SCRIPT_SHA_MISMATCH; exit 1; }
$V/python -m py_compile /opt/ntl/train_qwen3_lora.py && echo SCRIPT_OK
export PATH=/opt/ntl/venv/bin:$PATH
export WORKING_DIR=/kaggle/working
cd /opt/ntl
kaggle competitions download -c name-that-llm -p /opt/ntl/dl
cd /opt/ntl/dl && unzip -o *.zip && cp train.csv /kaggle/input/name-that-llm/train.csv
cd /opt/ntl
upload_outputs () {
  rm -rf /opt/ntl/out-dataset && mkdir -p /opt/ntl/out-dataset
  cp /kaggle/working/oof_qwen3_lora.npz /opt/ntl/out-dataset/ 2>/dev/null
  cp /kaggle/working/training_summary.json /opt/ntl/out-dataset/ 2>/dev/null
  cp -r /kaggle/working/qwen3_lora_stage2_final /opt/ntl/out-dataset/ 2>/dev/null
  cp -r /kaggle/working/qwen3_lora_stage1 /opt/ntl/out-dataset/ 2>/dev/null
  tail -c 200000 /opt/ntl/train.log > /opt/ntl/out-dataset/train.log 2>/dev/null
  tail -c 100000 /opt/ntl/runner.log > /opt/ntl/out-dataset/runner.log 2>/dev/null
  { date -u +%FT%TZ; nvidia-smi 2>/dev/null | head -20; df -h / | tail -1; ls -la /kaggle/working 2>/dev/null; } > /opt/ntl/out-dataset/heartbeat.txt 2>/dev/null
  cat > /opt/ntl/out-dataset/dataset-metadata.json <<'META_EOF'
{"id":"ibet01/ntl-v2-weights-qwen3-lora","licenses":[{"name":"CC-BY-SA-4.0"}],"title":"NTL v2 weights - Qwen3-8B LoRA M2 (Nebius run)"}
META_EOF
  if [ -f /opt/ntl/.dataset_created ]; then
    kaggle datasets version -p /opt/ntl/out-dataset -m "auto update $(date -u +%FT%TZ)"
  else
    kaggle datasets create -p /opt/ntl/out-dataset && touch /opt/ntl/.dataset_created
  fi
}
( sleep 300; upload_outputs; while true; do sleep 900; upload_outputs; done ) &
UPLOADER_PID=$!
$V/python /opt/ntl/train_qwen3_lora.py > /opt/ntl/train.log 2>&1
echo "TRAIN_EXIT=$?"
kill $UPLOADER_PID 2>/dev/null
upload_outputs
touch /opt/ntl/DONE
sleep 60
shutdown -h now
