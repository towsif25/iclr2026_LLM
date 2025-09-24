#!/bin/bash

set -x

export PYTHONUNBUFFERED=1

MODEL_PATH=/scratch/pioneer/jobs/job.2746985.pioneer/qwen2.5_7b_math_sft_full_3_10k_noplan_fom_train/checkpoints/qwen2.5_7b_math_sft_full_3_10k_noplan_fom_train  # replace it with your local file path

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    worker.actor.model.model_path=${MODEL_PATH}
