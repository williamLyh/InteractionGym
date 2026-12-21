#!/bin/bash
# RoboDojo's eval loop with the IG_Bridge policy: each layout ig_voice_<i> becomes an episode served on :${IG_BRIDGE_PORT:-18770}
# (run it in tmux). Env: RD (RoboDojo root), RD_ENV (its Python env), GPU, EVAL_NUM (episodes: the number of layouts).
RD=${RD:-/home/work/robodojo/RoboDojo}
RD_ENV=${RD_ENV:-/home/work/robodojo/env}
export OMNI_KIT_ACCEPT_EULA=YES TERM=xterm-256color PIP_USER=0 PYTHONNOUSERSITE=1
source "$(dirname "$(command -v conda || echo /root/miniconda3/bin/conda)")/activate" "$RD_ENV"
cd "$RD"
bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/IG_Bridge --task ig_voice --ckpt none --policy-env "$RD_ENV" --eval-env "$RD_ENV" \
  --env-cfg arx_x5_ig --action-type joint --seed 0 --policy-gpu "${GPU:-0}" --env-gpu "${GPU:-0}" --eval-num "${EVAL_NUM:-4}"
