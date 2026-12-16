#!/usr/bin/env bash
# Runs on the GPU node. Usage: bash node_run.sh GROUP   (GROUP = control | qwen | coder)
# Expects ~/iar/{src,data} copied, and the HF token at ~/.cache/huggingface/token (never echoed).
set -euo pipefail
P=()
GROUP=$1; cd ~/iar; mkdir -p ~/out/logs ~/out/results
LOG=~/out/logs/run_${GROUP}.log
exec > >(tee -a "$LOG") 2>&1
echo "$(date -u +%FT%TZ) start group=$GROUP"; nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
rm -rf ~/venv; python3 -m venv ~/venv
~/venv/bin/pip install -q -U pip
~/venv/bin/pip install -q "torch==2.7.0"
~/venv/bin/pip install -q "transformers==4.57.1" "peft==0.17.1" "accelerate" "hf_transfer" "numpy>=1.26,<2.3" "pillow>=10"
~/venv/bin/python -c "import torch,transformers,peft; print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'tf',transformers.__version__,'peft',peft.__version__)"
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
dl() { ~/venv/bin/python -I -c "from huggingface_hub import snapshot_download as s; s('$1', revision='$2', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.jinja','*.txt'])" >/dev/null && echo "downloaded $1@$2"; }
sc() { local tag=$1; shift; ~/venv/bin/python -I src/score.py --tag "$tag" --out ~/out/results "$@"; }
case $GROUP in
 control)
  dl meta-llama/Llama-3.1-8B-Instruct 0e9e39f249a16976918f6564b8830bc894c89659
  dl facebook/Meta-SecAlign-8B fb9b039b45ab4fe5e94517efaaf19f80f4fedda1
  sc llama31_8b  --model meta-llama/Llama-3.1-8B-Instruct --rev 0e9e39f249a16976918f6564b8830bc894c89659 --items data/items_llama_input.jsonl data/items_llama_plain.jsonl
  sc secalign_8b --model meta-llama/Llama-3.1-8B-Instruct --rev 0e9e39f249a16976918f6564b8830bc894c89659 --adapter facebook/Meta-SecAlign-8B --adapter-rev fb9b039b45ab4fe5e94517efaaf19f80f4fedda1 --items data/items_llama_input.jsonl data/items_llama_plain.jsonl ;;
 qwen)
  dl Qwen/Qwen2.5-7B-Instruct a09a35458c702b33eeacc393d103063234e8bc28 & P+=($!)
  dl Agent-Ark/Toucan-Qwen2.5-7B-Instruct-v0.1 3f00c3e52cd2e583e29623f508442f55daea8b27 & P+=($!)
  dl emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold 9302d4a30879dea4da6781f55bcea76a7bf799ce & P+=($!)
  for p in ${P[@]}; do wait $p; done
  sc qwen25_7b --model Qwen/Qwen2.5-7B-Instruct --rev a09a35458c702b33eeacc393d103063234e8bc28 --items data/items_qwen.jsonl
  sc toucan_7b --model Agent-Ark/Toucan-Qwen2.5-7B-Instruct-v0.1 --rev 3f00c3e52cd2e583e29623f508442f55daea8b27 --items data/items_qwen.jsonl
  sc toolrl_7b --model emrecanacikgoz/Qwen2.5-7B-Instruct-ToolRL-grpo-cold --rev 9302d4a30879dea4da6781f55bcea76a7bf799ce --items data/items_qwen.jsonl ;;
 coder)
  dl Qwen/Qwen2.5-Coder-7B-Instruct c03e6d358207e414f1eca0bb1891e29f1db0e242 & P+=($!)
  dl SWE-bench/SWE-agent-LM-7B a44fce0216647696a7437126e82fc1eaa34008d7 & P+=($!)
  for p in ${P[@]}; do wait $p; done
  sc coder25_7b  --model Qwen/Qwen2.5-Coder-7B-Instruct --rev c03e6d358207e414f1eca0bb1891e29f1db0e242 --items data/items_qwen.jsonl
  sc sweagent_7b --model SWE-bench/SWE-agent-LM-7B --rev a44fce0216647696a7437126e82fc1eaa34008d7 --items data/items_qwen.jsonl ;;
esac
echo "$(date -u +%FT%TZ) group $GROUP done"; touch ~/out/results/GROUP_${GROUP}_DONE
