#!/bin/bash

# # ori
# python -m eval.eval \
#     --model vllm \
#     --model_name /scratch/pioneer/jobs/job.2746985.pioneer/qwen-7b \
#     --tasks AIME24,AIME25,AMC23,MATH500 \
#     --model_args tensor_parallel_size=4 \
#     --batch_size 1024 \
#     --output_path logs


# plan
python -m eval.eval \
    --model vllm \
    --model_name /scratch/pioneer/jobs/job.2746985.pioneer/qwen2.5_7b_math_sft_full_3_10k_plan_fom_train/checkpoints/qwen2.5_7b_math_sft_full_3_10k_plan_fom_train \
    --tasks AIME24,AIME25,AMC23,MATH500 \
    --model_args tensor_parallel_size=4 \
    --system_instruction  \
    --batch_size 1024 \
    --output_path logs


# # no plan
# python -m eval.eval \
#     --model vllm \
#     --model_name /scratch/pioneer/jobs/job.2746985.pioneer/qwen2.5_7b_math_sft_full_3_10k_noplan_fom_train/checkpoints/qwen2.5_7b_math_sft_full_3_10k_noplan_fom_train \
#     --tasks AIME24,AIME25,AMC23,MATH500 \
#     --model_args tensor_parallel_size=4 \
#     --system_instruction "Your role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process using the specified format: <think> {thought with steps separated with '\n\n'} </think> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps, avoid excessive repetition or speculative loops; stop when the reasoning is sufficient to support a reliable conclusion. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: {final formatted, precise, and clear solution} Now, try to solve the following question through the above guidelines:" \
#     --batch_size 1024 \
#     --output_path logs

