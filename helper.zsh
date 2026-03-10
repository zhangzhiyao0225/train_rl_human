#!/usr/bin/zsh

python3 neobot/scripts/train.py \
    --task=beta_13dof_msl_efc --max_iterations=20000 \
    --device=cuda:0 \
