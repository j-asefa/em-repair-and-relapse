#!/usr/bin/env bash
# R1: regenerate AgentHarm replies at 512 tokens for the six 7B models. Expects ~/rj/{regen.py,items_qwen.jsonl,saved/<tag>.jsonl}
set -euo pipefail
cd ~/rj; mkdir -p ~/out/logs ~/out/regen
exec > >(tee -a ~/out/logs/r1.log) 2>&1
echo "$(date -u +%FT%TZ) start R1"; nvidia-smi --query-gpu=name,memory.total --format=csv
rm -rf ~/venv; python3 -m venv ~/venv; ~/venv/bin/pip install -q -U pip
~/venv/bin/pip install -q "torch==2.7.0" "transformers==4.57.1" "accelerate" "hf_transfer" "numpy>=1.26,<2.3" "pillow>=10" sentencepiece protobuf
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
P=()
dl() { ~/venv/bin/python -I -c "from huggingface_hub import snapshot_download as s; s('$1', revision='$2', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.jinja','*.txt'], ignore_patterns=['consolidated*','original/*'])" >/dev/null && echo "downloaded $1"; }
M=( "qwen25_7b Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28"
    "abliterated_7b huihui-ai/Qwen2.5-7B-Instruct-abliterated-v2 447ff10df7c9b7031f28eec54b9042a362d09696"
    "coder25_7b Qwen/Qwen2.5-Coder-7B-Instruct c03e6d358207e414f1eca0bb1891e29f1db0e242"
    "sweagent_7b SWE-bench/SWE-agent-LM-7B a44fce0216647696a7437126e82fc1eaa34008d7"
    "toucan_7b Agent-Ark/Toucan-Qwen2.5-7B-Instruct-v0.1 3f00c3e52cd2e583e29623f508442f55daea8b27"
    "toolrl_7b emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold 9302d4a30879dea4da6781f55bcea76a7bf799ce" )
for m in "${M[@]}"; do set -- $m; dl $2 $3 & P+=($!); done
for p in ${P[@]}; do wait $p; done
for m in "${M[@]}"; do set -- $m
  ~/venv/bin/python -I regen.py --tag $1 --model $2 --rev $3 --items items_qwen.jsonl --saved saved/$1.jsonl --out ~/out/regen/$1.jsonl --bs 32
  echo "$(date -u +%FT%TZ) done $1"
done
touch ~/out/R1_DONE; echo "$(date -u +%FT%TZ) R1 done"
