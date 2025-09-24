#!/bin/bash

set -x

export PYTHONUNBUFFERED=1

#MODEL_PATH=/scratch/pioneer/jobs/job.2820035.pioneer/Qwen_Qwen3-8B

#MODEL_PATH=/scratch/pioneer/jobs/job.2820035.pioneer/Qwen_Qwen2.5-7B-Instruct

MODEL_PATH=/scratch/pioneer/jobs/job.2820035.pioneer/Qwen_Qwen3-14B

#MODEL_PATH=/scratch/pioneer/jobs/job.2746985.pioneer/qwen2.5_7b_math_sft_full_3_10k_plan_fom_train/checkpoints/qwen2.5_7b_math_sft_full_3_10k_plan_fom_train  # replace it with your local file path

#MODEL_PATH=/scratch/pioneer/jobs/job.2746985.pioneer/qwen2.5_7b_math_sft_full_3_10k_plan_fom_train

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    worker.actor.model.model_path=${MODEL_PATH}


#Qwen/Qwen2.5-7B-Instruct, Qwen/Qwen3-8B, and Qwen/Qwen3-14B