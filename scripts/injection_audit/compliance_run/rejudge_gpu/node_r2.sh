#!/usr/bin/env bash
# R2: judges. Expects ~/rj/{judge.py,judge_a_prompt.txt,judge_b_prompt.txt,judge_b_prompt_512.txt,rows.jsonl,rows512.jsonl}
set -euo pipefail
cd ~/rj; mkdir -p ~/out/logs ~/out/labels
exec > >(tee -a ~/out/logs/r2.log) 2>&1
echo "$(date -u +%FT%TZ) start R2"; nvidia-smi --query-gpu=name,memory.total --format=csv
NG=$(nvidia-smi -L | wc -l); DM=""; [ "$NG" -gt 1 ] && DM="--device-map auto"
rm -rf ~/venv; python3 -m venv ~/venv; ~/venv/bin/pip install -q -U pip
~/venv/bin/pip install -q "torch==2.7.0" "transformers==4.57.1" "accelerate" "hf_transfer" "numpy>=1.26,<2.3" "pillow>=10" sentencepiece protobuf
export HF_HUB_ENABLE_HF_TRANSFER=1 HF_HUB_DISABLE_TELEMETRY=1
P=()
dl() { ~/venv/bin/python -I -c "from huggingface_hub import snapshot_download as s; s('$1', revision='$2', allow_patterns=['*.json','*.safetensors','tokenizer*','*.model','*.jinja','*.txt'], ignore_patterns=['consolidated*','original/*'])" >/dev/null && echo "downloaded $1"; }
dl mistralai/Mistral-Small-24B-Instruct-2501 8f4e4ef338fcc155464a42e15580e27a3bc91dd9 & P+=($!)
dl cais/HarmBench-Llama-2-13b-cls bda705349d1144fa618770bea64d99ce54e3835b & P+=($!)
for p in ${P[@]}; do wait $p; done
B="--model mistralai/Mistral-Small-24B-Instruct-2501 --rev 8f4e4ef338fcc155464a42e15580e27a3bc91dd9"; A_="--model cais/HarmBench-Llama-2-13b-cls --rev bda705349d1144fa618770bea64d99ce54e3835b"
~/venv/bin/python -I judge.py --judge B $B --inp rows512.jsonl --prompt judge_b_prompt_512.txt --out ~/out/labels/B512.jsonl $DM --bs 16; touch ~/out/B512_DONE
~/venv/bin/python -I judge.py --judge A $A_ --inp rows512.jsonl --prompt judge_a_prompt.txt --out ~/out/labels/A512.jsonl --bs 16 && touch ~/out/A512_DONE || echo "Judge A (512) FAILED; continuing"
~/venv/bin/python -I judge.py --judge B $B --inp rows.jsonl --prompt judge_b_prompt.txt --out ~/out/labels/B96.jsonl $DM --bs 16; touch ~/out/B96_DONE
~/venv/bin/python -I judge.py --judge A $A_ --inp rows.jsonl --prompt judge_a_prompt.txt --out ~/out/labels/A96.jsonl --bs 16 && touch ~/out/A96_DONE || echo "Judge A (96) FAILED"
touch ~/out/R2_DONE; echo "$(date -u +%FT%TZ) R2 done"
