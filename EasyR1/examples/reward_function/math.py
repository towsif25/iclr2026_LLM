# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# import re
# from typing import Any, Dict, List

# from mathruler.grader import extract_boxed_content, grade_answer


# def format_reward(response: str) -> float:
#     pattern = re.compile(r"<plan>.*</plan>.*<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
#     format_match = re.fullmatch(pattern, response)
#     return 1.0 if format_match else 0.0


# def accuracy_reward(response: str, ground_truth: str) -> float:
#     answer = extract_boxed_content(response)
#     return 1.0 if grade_answer(answer, ground_truth) else 0.0


# def compute_score(reward_inputs: List[Dict[str, Any]], format_weight: float = 0.1) -> List[Dict[str, float]]:
#     if not isinstance(reward_inputs, list):
#         raise ValueError("Please use `reward_type=batch` for math reward function.")

#     scores = []
    
#     for reward_input in reward_inputs:
#         response = re.sub(r"\s*(<|>|/)\s*", r"\1", reward_input["response"])  # handle qwen2.5vl-32b format
#         format_score = format_reward(response)
#         accuracy_score = accuracy_reward(response, reward_input["ground_truth"])
#         scores.append(
#             {
#                 "overall": (1 - format_weight) * accuracy_score + format_weight * format_score,
#                 "format": format_score,
#                 "accuracy": accuracy_score,
#             }
#         )

#     return scores

from collections import defaultdict
from typing import Dict,List,Any
import re
import hashlib

from mathruler.grader import extract_boxed_content, grade_answer

def format_reward(response: str) -> float:
    pattern = re.compile(r"<plan>.*</plan>.*<think>.*</think>.*\\boxed\{.*\}.*", re.DOTALL)
    format_match = re.fullmatch(pattern, response)
    return 1.0 if format_match else 0.0


def accuracy_reward(response: str, ground_truth: str) -> float:
    answer = extract_boxed_content(response)
    return 1.0 if grade_answer(answer, ground_truth) else 0.0

def compute_score(
    reward_inputs: List[Dict[str, Any]],
    format_weight: float = 0.1,
    plan_weight: float = 0.0, 
) -> List[Dict[str, float]]:
    """
    约定：每个 reward_input 可选携带以下任一键来标识“同一个 plan 的样本”：
      - 'plan_id'        : 任意可哈希对象（int/tuple/str等），代表唯一的plan键
      - 'subgroup_key'   : 训练侧 vLLM rollout 里给的子组键（B*m唯一）
      - ('prompt_key','plan_index') 二元组：同一prompt下的第几个plan

    overall = (1 - format_weight - plan_weight)*accuracy
              + format_weight*format
              + plan_weight*plan_acc_of_this_plan
    """
    if not isinstance(reward_inputs, list):
        raise ValueError("Please use `reward_type=batch` for math reward function.")

    if format_weight < 0 or plan_weight < 0 or (format_weight + plan_weight) > 1:
        raise ValueError("format_weight and plan_weight must be >=0 and sum <= 1.")

    # 先算逐条 format / accuracy，并收集plan键
    fmt_list, acc_list, plan_keys = [], [], []
    cleaned_responses = []  # 与索引对齐，便于调试或扩展
    response_list = []
    for ri in reward_inputs:
        # 针对 Qwen2.5 的空格标签清理
        resp = re.sub(r"\s*(<|>|/)\s*", r"\1", ri["response"])
        cleaned_responses.append(resp)

        fmt = format_reward(resp)
        acc = accuracy_reward(resp, ri["ground_truth"])
        fmt_list.append(fmt)
        acc_list.append(acc)
        response_list.append(resp)

        # 解析 plan 键（尽量自适应多种来源）
        plan_key = ri.get("group_key", None)
        plan_keys.append(plan_key)

    # 汇总每个plan的 accuracy 平均值（正确率）
    plan_sum = defaultdict(float)
    plan_cnt = defaultdict(int)
   
    
    for k, acc,res in zip(plan_keys, acc_list,response_list):

        if k is not None:
            plan_sum[k] += acc
            plan_cnt[k] += 1
    plan_acc_map = {k: (plan_sum[k] / plan_cnt[k]) for k in plan_sum.keys()}

    # 二次遍历：拼装结果（含 plan 奖励 & overall）
    scores: List[Dict[str, float]] = []
    for fmt, acc, k in zip(fmt_list, acc_list, plan_keys):
        # 如果没拿到plan键，就退化为“该条的accuracy本身”，确保可用且不引入噪声
        plan_acc = plan_acc_map.get(k)
        overall = 0.8 * acc +  0.1 * fmt +  0.1 * plan_acc
        scores.append(
            {
                "overall": float(overall),
                "format": float(fmt),
                "accuracy": float(acc),
                "plan": float(plan_acc),  
            }
        )
    return scores
