#!/usr/bin/env bash
# deploy.sh GROUP IP : copy code+items+HF token to node and start node_run.sh detached. Token is never printed.
set -euo pipefail
G=$1; IP=$2; R=~/projects/loop-launch/injection-audit-run
S="ssh -i $HOME/.ssh/lambda_ed25519 -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 ubuntu@$IP"
$S 'mkdir -p ~/iar/src ~/iar/data ~/.cache/huggingface && chmod 700 ~/.cache/huggingface'
scp -q -i ~/.ssh/lambda_ed25519 $R/src/score.py $R/src/node_run.sh ubuntu@$IP:iar/src/
case $G in control) F=$R/data/items_llama_*.jsonl;; *) F=$R/data/items_qwen.jsonl;; esac
scp -q -i ~/.ssh/lambda_ed25519 $F ubuntu@$IP:iar/data/
$S 'umask 077; cat > ~/.cache/huggingface/token' < ~/.cache/huggingface/token
$S "cd ~/iar && sha256sum data/*.jsonl src/score.py && (setsid nohup bash src/node_run.sh $G > /dev/null 2>&1 < /dev/null &); sleep 2; pgrep -f node_run.sh >/dev/null && echo started-$G"
