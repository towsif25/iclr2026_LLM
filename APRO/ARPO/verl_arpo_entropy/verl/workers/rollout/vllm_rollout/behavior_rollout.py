# # Copyright 2024 Bytedance Ltd. and/or its affiliates
# #
# # Licensed under the Apache License, Version 2.0 (the "License");
# # you may not use this file except in compliance with the License.
# # You may obtain a copy of the License at
# #
# #     http://www.apache.org/licenses/LICENSE-2.0
# #
# # Unless required by applicable law or agreed to in writing, software
# # distributed under the License is distributed on an "AS IS" BASIS,
# # WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# # See the License for the specific language governing permissions and
# # limitations under the License.

# import concurrent.futures
# import importlib
# import logging
# import os
# import time
# import random
# from copy import deepcopy
# from typing import Dict, List, Counter

# import numpy as np
# import torch
# from omegaconf import DictConfig, OmegaConf
# from tensordict import TensorDict

# from verl import DataProto
# from verl.third_party.vllm import vllm_version
# from verl.utils.debug import GPUMemoryLogger
# from verl.utils.torch_functional import get_response_mask, pad_sequence_to_length
# from verl.workers.rollout.tools.base_tool import BaseTool
# from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import vLLMRollout as Rollout, _pre_process_inputs, _repeat_interleave
# import math
# logger = logging.getLogger(__file__)
# logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))

# class vLLMRollout(Rollout):

#     def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
#         super().__init__(model_path, config, tokenizer, model_hf_config, **kwargs)
#         self.tokenizer = tokenizer
#         self.initial_rollouts = self.config.get("initial_rollouts", self.config['n'])
#         self.logprobs = 10 # entropy
#         self.initial_entropy_dict = {} 

#     def _calc_entropy(self, logprobs):
#             if not logprobs:
#                 return 0.0
#             p_list = [math.exp(l) for l in logprobs]
#             entropy = -sum(p * l for p, l in zip(p_list, logprobs))
#             return entropy

#     @GPUMemoryLogger(role="vllm rollout spmd with tools", logger=logger)
#     @torch.no_grad()
#     def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
#         if vllm_version in ('0.5.4', '0.6.3') and self.config.free_cache_engine:
#             self.inference_engine.init_cache_engine()

#         input_ids = prompts.batch['input_ids']
#         attention_mask = prompts.batch['attention_mask']
#         position_ids = prompts.batch['position_ids']
#         eos_token_id = self.tokenizer.eos_token_id
#         batch_size = input_ids.size(0)
        
#         do_sample = prompts.meta_info.get('do_sample', True)
#         is_validate = prompts.meta_info.get('validate', False)
        
#         beam_size = self.beam_size
#         if not do_sample:
#             kwargs.update({
#                 'best_of': 1, 'top_p': 1.0, 'top_k': -1,
#                 'min_p': 0.0, 'temperature': 0, 'n': 1
#             })
#             beam_size = 1
#         elif is_validate:
#             kwargs.update({
#                 'top_k': self.config.val_kwargs.top_k,
#                 'top_p': self.config.val_kwargs.top_p,
#                 'temperature': self.config.val_kwargs.temperature,
#                 'n': 1  # 验证模式下使用单个样本
#             })
#             beam_size = 1
        
#         # fix oov error
#         kwargs["allowed_token_ids"] = list(self.tokenizer.get_vocab().values())

#         with self.update_sampling_params(**kwargs):
#             num_samples = self.sampling_params.n

#             prompt_token_ids_list = [_pre_process_inputs(self.pad_token_id, prompt) for prompt in input_ids]

#             # State for each sample in the batch
#             # 为每个样本创建初始rollout，数量由initial_rollouts控制
#             initial_rollouts = self.initial_rollouts
#             initial_rollouts = min(initial_rollouts, num_samples)  # 但不超过num_samples

#             curr_inputs = []
#             init_inputs = []
#             result_masks = []
#             call_counters = []
#             active_indices = []
            
#             # 创建初始样本
#             for i, ids in enumerate(prompt_token_ids_list):
#                 for _ in range(initial_rollouts):
#                     curr_inputs.append(ids.copy())
#                     init_inputs.append(ids.copy())
#                     result_masks.append([])
#                     call_counters.append(0)
#                     active_indices.append(len(curr_inputs) - 1)
            
#             # Track rollouts per original sample
#             rollouts_per_sample = [initial_rollouts] * batch_size  # 每个样本初始有initial_rollouts个rollout
#             # 初始时每个样本有多个索引
#             sample_to_indices = {i: [i * initial_rollouts + j for j in range(initial_rollouts)] for i in range(batch_size)}

#             max_len = self.config.response_length

#             while active_indices:
#                 active_prompts = [curr_inputs[i] for i in active_indices]
#                 logger.debug(f"rollouts_per_sample: {rollouts_per_sample}")
#                 logger.debug(f"active_indices: {active_indices}")
#                 logger.debug(f"active_prompts: {active_prompts}")

#                 # Update max_tokens for each active sample
#                 with self.update_sampling_params(
#                     n=1,
#                     stop=self.stop_sequences,
#                     max_tokens=max(1, max((max_len - (len(curr_inputs[i]) - len(init_inputs[i])) for i in active_indices))),
#                     detokenize=True,
#                     logprobs = self.logprobs
#                 ):
#                     outputs = self.inference_engine.generate(
#                         prompt_token_ids=active_prompts,
#                         sampling_params=self.sampling_params,
#                         use_tqdm=False
#                     )
#                 # ========== Entropy Variation Monitoring ==========
#                 vocab_size = len(self.tokenizer.get_vocab())
#                 entropy_norm_factor = math.log(vocab_size)
#                 current_entropy_dict = {}
#                 for i, out_idx in enumerate(active_indices):
#                     output = outputs[i]
#                     logprobs = []
#                     tokens = output.outputs[0].token_ids
#                     for j in range(min(20, len(tokens))):
#                         try:
#                             logprob_info = output.outputs[0].logprobs[j]
#                         except Exception:
#                             logprob_info = output.outputs[0].logprobs[-1]
#                         token_list = list(logprob_info.values())
#                         token_logprobs = [token.logprob for token in token_list]
#                         logprobs.extend(token_logprobs)
#                     if logprobs:
#                         entropy = self._calc_entropy(logprobs) / entropy_norm_factor
#                     else:
#                         entropy = 0.0
#                     current_entropy_dict[out_idx] = entropy
#                     if out_idx not in self.initial_entropy_dict:
#                         self.initial_entropy_dict[out_idx] = entropy
#                 # ============================

#                 next_active_indices = []

#                 for i, out_idx in enumerate(active_indices):
#                     output = outputs[i]
#                     generated_tokens = output.outputs[0].token_ids

#                     curr_inputs[out_idx].extend(generated_tokens)
#                     result_masks[out_idx].extend([1] * len(generated_tokens))
                    
#                     # # Debug information
#                     # decoded_text = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
#                     # logger.debug(f"  Sample {out_idx} output:")
#                     # logger.debug(f"  Token IDs: {generated_tokens}")
#                     # logger.debug(f"  Text: {decoded_text}")

#                     # total_futures = len(futures)
#                     # completed_futures = 0
#                     # logger.debug(f"Submitted {total_futures} tool requests for execution")
#                     # for future in concurrent.futures.as_completed(futures):
#                     #     completed_futures += 1
#                     #     fut_info = futures[future]
#                     #     idx = fut_info["index"]
#                     #     tag = fut_info["tag"]
#                     #     try:
#                     #         result = future.result(timeout=self.tool_timeout)
#                     #         # 解析工具执行结果
#                     #         success = result["success"]
#                     #         retry_count = result["retry_count"]
#                     #         execution_time = result["execution_time"]
#                     #         result_text = result["result"]
                            
#                     #         # 更新统计信息
#                     #         if success:
#                     #             tool_metrics["tools/successful_calls"] += 1
#                     #             success_per_tool[tag] += 1
#                     #             logger.info(f"Tool({tag}) for sample {idx} completed successfully in {execution_time:.2f}s, result length: {len(result_text)}")
#                     #         else:
#                     #             tool_metrics["tools/failed_calls"] += 1
#                     #             result_text = f"Tool({tag}) returned empty output."
#                     #             logger.warning(f"Tool({tag}) for sample {idx} failed after {retry_count} retries, execution time: {execution_time:.2f}s")
                            
#                     #         tool_metrics["tools/total_execution_time"] += execution_time
#                     #         tool_metrics["tools/max_execution_time"] = max(tool_metrics["tools/max_execution_time"], execution_time)
#                     #         tool_metrics["tools/total_retries"] += retry_count
#                     #         tool_metrics["tools/max_retries"] = max(tool_metrics["tools/max_retries"], retry_count)
                            
#                     #         # 更新每个工具的时间统计
#                     #         total_time_per_tool[tag] += execution_time
                            
#                     #         if not result_text:
#                     #             result_text = f"Tool({tag}) returned empty output."
#                     #             logger.warning(f"Tool({tag}) for sample {idx} returned empty output, execution time: {execution_time:.2f}s")
#                     #         else:
#                     #             logger.debug(f"Tool({tag}) result: {result_text}")
                                
#                     #     except Exception as e:
#                     #         logger.error(f"Tool({tag}) execution failed for sample {idx}: {e}")
#                     #         result_text = f"Error: Tool({tag}) execution failed with message: {e}"
#                     #         tool_metrics["tools/failed_calls"] += 1
                        
#                     #     logger.debug(f"Tool completion progress: {completed_futures}/{total_futures} ({completed_futures/total_futures*100:.1f}%)")
#                     #     formatted_result = f" <result>\n{result_text}\n</result>"
#                     #     result_tokens = self.tokenizer.encode(formatted_result)
#                     #     logger.debug(f"Result for tool({tag}), sample {idx} tokenized to {len(result_tokens)} tokens")
#                     #     curr_inputs[idx].extend(result_tokens)
#                     #     result_masks[idx].extend([0] * len(result_tokens))

#                 final_active_indices = []
#                 for idx in next_active_indices:
#                     response_len = len(curr_inputs[idx]) - len(init_inputs[idx])
#                     if response_len < max_len:
#                         final_active_indices.append(idx)
                
#                 # Apply beam search: split active samples into multiple branches
#                 new_indices = []
#                 new_inputs = []
#                 new_init_inputs = []
#                 new_result_masks = []
#                 new_call_counters = []
#                 new_sample_origins = []  # 记录每个新分支对应的原始样本
                
#                 # Map from original sample index to its active rollouts
#                 active_by_sample = {}
#                 for idx in final_active_indices:
#                     # Find which original sample this index belongs to
#                     orig_sample = None
#                     for sample_idx, indices in sample_to_indices.items():
#                         if idx in indices:
#                             orig_sample = sample_idx
#                             break
                    
#                     if orig_sample is not None:
#                         if orig_sample not in active_by_sample:
#                             active_by_sample[orig_sample] = []
#                         active_by_sample[orig_sample].append(idx)
                
        
#                 for orig_sample, active_idxs in active_by_sample.items():
#                     remaining_slots = num_samples - rollouts_per_sample[orig_sample]
#                     if remaining_slots <= 0:
#                         continue
#                     branches_created = 0
#                     for source_idx in active_idxs:
#                         branches_per_idx = min(beam_size - 1, remaining_slots - branches_created)
#                         if branches_per_idx <= 0:
#                             break
#                         for _ in range(branches_per_idx):
#                             # ==== Entropy-based Adaptive Beaming ====
                            
#                             entropy_now = current_entropy_dict.get(source_idx, 0.0)
#                             entropy_init = self.initial_entropy_dict.get(source_idx, 0.0)
#                             entropy_delta = entropy_now - entropy_init
#                             prob = random.random() - self.entropy_weight * entropy_delta
                    
#                             prob = max(0.0, min(1.0, prob))
#                             if prob > self.branch_probability: 
#                                 continue
#                             # ==== END ====
#                             new_inputs.append(curr_inputs[source_idx].copy())
#                             new_init_inputs.append(init_inputs[source_idx].copy())
#                             new_result_masks.append(result_masks[source_idx].copy())
#                             new_call_counters.append(call_counters[source_idx])
#                             new_sample_origins.append(orig_sample)
#                             rollouts_per_sample[orig_sample] += 1
#                             branches_created += 1
#                         if branches_created >= remaining_slots:
#                             break


#                 # Add non-active samples that still need more rollouts
#                 for orig_sample in range(batch_size):
#                     if orig_sample not in active_by_sample and rollouts_per_sample[orig_sample] < num_samples:
#                         # 对于不活跃样本，每次只新增一个branch
#                         branches_to_add = min(1, num_samples - rollouts_per_sample[orig_sample])
#                         if branches_to_add <= 0:
#                             continue
                            
#                         # Use first index of this sample as template
#                         source_idx = sample_to_indices[orig_sample][0]
                        
#                         # Create new branches
#                         for _ in range(branches_to_add):
#                             new_inputs.append(init_inputs[source_idx].copy())
#                             new_init_inputs.append(init_inputs[source_idx].copy())
#                             new_result_masks.append([])
#                             new_call_counters.append(0)
#                             new_sample_origins.append(orig_sample)  # 记录原始样本
#                             rollouts_per_sample[orig_sample] += 1
                
#                 # Add new branches to existing lists
#                 if new_inputs:
#                     start_idx = len(curr_inputs)
#                     curr_inputs.extend(new_inputs)
#                     init_inputs.extend(new_init_inputs)
#                     result_masks.extend(new_result_masks)
#                     call_counters.extend(new_call_counters)
                    
#                     # Add new indices to active list
#                     final_active_indices.extend(range(start_idx, start_idx + len(new_inputs)))
                    
#                     # 使用正确的原始样本信息更新映射
#                     for i, new_idx in enumerate(range(start_idx, start_idx + len(new_inputs))):
#                         orig_sample = new_sample_origins[i]
#                         sample_to_indices.setdefault(orig_sample, []).append(new_idx)
                
#                 active_indices = final_active_indices

#             # 确保所有序列不超过max_len
#             for idx in range(len(curr_inputs)):
#                 response_len = len(curr_inputs[idx]) - len(init_inputs[idx])
#                 if response_len > max_len:
#                     offset = len(init_inputs[idx])
#                     curr_inputs[idx] = curr_inputs[idx][:offset + max_len]
#                     result_masks[idx] = result_masks[idx][:max_len]
            
#             # Reorganize outputs to match original batch structure and select up to num_samples per sample
#             output_sequences = []
#             output_result_masks = []
#             for i in range(batch_size):
#                 # Get all indices for this sample
#                 sample_indices = sample_to_indices.get(i, [])
#                 # Ensure we have exactly num_samples outputs per sample
#                 selected_indices = sample_indices[:num_samples]
                
#                 # If we have fewer rollouts than requested, duplicate the last one
#                 while len(selected_indices) < num_samples:
#                     if selected_indices:
#                         selected_indices.append(selected_indices[-1])
#                     else:
#                         break  # Should not happen but just in case
                        
#                 # Extract outputs for selected indices
#                 for idx in selected_indices:
#                     output_sequences.append(curr_inputs[idx][len(prompt_token_ids_list[i]):])
#                     output_result_masks.append(result_masks[idx])

#             padded_response_list = []
#             padded_result_mask_list = []
#             for output_ids, result_mask in zip(output_sequences, output_result_masks):
#                 logger.debug(f"len(output_ids): {len(output_ids)}, len(result_mask): {len(result_mask)}, output_ids: {output_ids}, result_mask: {result_mask}")
                
#                 assert len(output_ids) == len(result_mask), f"output_ids: {len(output_ids)}, result_mask: {len(result_mask)}"
                
#                 response = torch.tensor(output_ids)
#                 response = pad_sequence_to_length(response, self.config.response_length, self.pad_token_id)
                
#                 result_mask_tensor = torch.tensor(result_mask)
#                 result_mask_tensor = pad_sequence_to_length(result_mask_tensor, self.config.response_length, 0)
                
#                 padded_response_list.append(response)
#                 padded_result_mask_list.append(result_mask_tensor)
            
#             response = torch.stack(padded_response_list, dim=0).to(input_ids.device)
#             loss_mask = torch.stack(padded_result_mask_list, dim=0).to(input_ids.device)
            
#             non_tensor_batch = deepcopy(prompts.non_tensor_batch)
#             if num_samples > 1 and do_sample:
#                 input_ids = _repeat_interleave(input_ids, num_samples)
#                 attention_mask = _repeat_interleave(attention_mask, num_samples)
#                 position_ids = _repeat_interleave(position_ids, num_samples)
#                 if non_tensor_batch:
#                     for key, value in non_tensor_batch.items():
#                         if isinstance(value, np.ndarray):
#                             non_tensor_batch[key] = np.repeat(value, num_samples, axis=0)
#                         elif isinstance(value, list):
#                             non_tensor_batch[key] = [item for item in value for _ in range(num_samples)]

#             final_batch_size = input_ids.size(0)
#             seq = torch.cat([input_ids, response], dim=-1)

#             response_length = response.size(1)
#             delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device).unsqueeze(0).expand(final_batch_size, -1)

#             if position_ids.dim() == 3:  # for RoPE scaling like qwen2vl mrope
#                 delta_position_id = delta_position_id.view(final_batch_size, 1, -1).expand(final_batch_size, position_ids.size(1), -1)
#                 response_position_ids = position_ids[..., -1:].expand(-1, position_ids.size(1), -1) + delta_position_id
#             else:
#                 response_position_ids = position_ids[..., -1:] + delta_position_id

#             final_position_ids = torch.cat([position_ids, response_position_ids], dim=-1)

#             response_attention_mask = get_response_mask(response_id=response, eos_token=eos_token_id, dtype=attention_mask.dtype)
#             final_attention_mask = torch.cat((attention_mask, response_attention_mask), dim=-1)

#             loss_mask = loss_mask * response_attention_mask


        
#             batch = TensorDict({
#                 "prompts": input_ids,
#                 "responses": response,
#                 "input_ids": seq,
#                 "attention_mask": final_attention_mask,
#                 "loss_mask": loss_mask,
#                 "position_ids": final_position_ids,
#             }, batch_size=final_batch_size)

#         if vllm_version in ('0.5.4', '0.6.3') and self.config.free_cache_engine:
#             self.inference_engine.free_cache_engine()

#         data_proto = DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=meta_info)

#         return data_proto

# -*- coding: utf-8 -*-
"""
Entropy‑aware vLLM Rollout (tool‑free version)
=============================================

* 记录 token‑level 熵，挑选每条初始 rollout 中熵最高的 Top‑5 位置（排除首/尾）。
* 在这些高熵点各生成 `branch_per_entropy_spike` 个分支，形成 Tree‑of‑Thought。
* 完全移除了工具调用 / BaseTool 相关代码与变量。

与官方 Verl vLLMRollout 保持接口兼容，直接替换即可。
"""

from __future__ import annotations

import logging
import math
import os
import random
from copy import deepcopy
from typing import Dict, List

import numpy as np
import torch
from omegaconf import DictConfig
from tensordict import TensorDict

from verl import DataProto
from verl.third_party.vllm import vllm_version
from verl.utils.debug import GPUMemoryLogger
from verl.utils.torch_functional import get_response_mask, pad_sequence_to_length
from verl.workers.rollout.vllm_rollout.vllm_rollout_spmd import (
    vLLMRollout as Rollout,
    _pre_process_inputs,
    _repeat_interleave,
)

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class vLLMRollout(Rollout):
    """带 Tree‑of‑Thought 分支、无工具依赖的 vLLM rollout。"""

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
        super().__init__(model_path, config, tokenizer, model_hf_config, **kwargs)
        self.tokenizer = tokenizer
        self.initial_rollouts = self.config.get("initial_rollouts", self.config["n"])
        self.logprobs = 10  # vLLM 每 token 返回前 10 个 logprobs 便于计算熵
        # hyper‑params
        self.top_entropy_k = 5
        self.branch_per_entropy_spike = 3

    # ---------------------------------------------------------------------
    #  helper
    # ---------------------------------------------------------------------
    @staticmethod
    def _token_entropies(logprob_dicts: List[Dict[str, float]]) -> List[float]:
        ent_list = []
        for lp_dict in logprob_dicts:
            lps = [tok.logprob for tok in lp_dict.values()]
            if not lps:
                ent_list.append(0.0)
                continue
            probs = [math.exp(lp) for lp in lps]
            ent_list.append(-sum(p * lp for p, lp in zip(probs, lps)))
        return ent_list

    # ---------------------------------------------------------------------
    #  main
    # ---------------------------------------------------------------------
    @GPUMemoryLogger(role="entropy‑branch‑rollout", logger=logger)
    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:  # noqa: C901
        # ---------- init ----------
        if vllm_version in ("0.5.4", "0.6.3") and self.config.free_cache_engine:
            self.inference_engine.init_cache_engine()

        input_ids = prompts.batch["input_ids"]
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]
        eos_id = self.tokenizer.eos_token_id
        bs = input_ids.size(0)

        do_sample = prompts.meta_info.get("do_sample", True)
        is_val = prompts.meta_info.get("validate", False)

        beam_size = self.beam_size
        if not do_sample or is_val:
            kwargs.update({
                "best_of": 1,
                "top_p": 1.0,
                "top_k": -1,
                "temperature": 0.0 if not do_sample else self.config.val_kwargs.temperature,
                "n": 1,
            })
            beam_size = 1
        kwargs["allowed_token_ids"] = list(self.tokenizer.get_vocab().values())

        with self.update_sampling_params(**kwargs):
            num_samples = self.sampling_params.n
            prompt_tok_lists = [_pre_process_inputs(self.pad_token_id, ids) for ids in input_ids]

            # ---------------- pool ----------------
            init_r = min(self.initial_rollouts, num_samples)
            curr_inputs, init_inputs, masks, active = [], [], [], []
            for i, p in enumerate(prompt_tok_lists):
                for _ in range(init_r):
                    curr_inputs.append(p.copy())
                    init_inputs.append(p.copy())
                    masks.append([])
                    active.append(len(curr_inputs) - 1)
            rollouts_per_sample = [init_r] * bs
            sample_map = {i: [i * init_r + j for j in range(init_r)] for i in range(bs)}

            ent_map: Dict[int, List[float]] = {i: [] for i in range(len(curr_inputs))}
            branched: Dict[int, set[int]] = {i: set() for i in range(len(curr_inputs))}
            max_len = self.config.response_length
            norm = math.log(len(self.tokenizer.get_vocab()))

            # =================== loop ===================
            while active:
                prompt_batch = [curr_inputs[i] for i in active]
                with self.update_sampling_params(
                    n=1,
                    stop=self.stop_sequences,
                    max_tokens=max(1, max(max_len - (len(curr_inputs[i]) - len(init_inputs[i])) for i in active)),
                    detokenize=True,
                    logprobs=self.logprobs,
                ):
                    outs = self.inference_engine.generate(
                        prompt_token_ids=prompt_batch,
                        sampling_params=self.sampling_params,
                        use_tqdm=False,
                    )
                nxt_active: List[int] = []
                for li, gi in enumerate(active):
                    gen_toks = outs[li].outputs[0].token_ids
                    logprob_dicts = [outs[li].outputs[0].logprobs[j] for j in range(len(gen_toks))]
                    # update seq
                    curr_inputs[gi].extend(gen_toks)
                    masks[gi].extend([1] * len(gen_toks))
                    # update entropy
                    ent_map[gi].extend([e / norm for e in self._token_entropies(logprob_dicts)])
                    # remain active?
                    if len(curr_inputs[gi]) - len(init_inputs[gi]) < max_len:
                        nxt_active.append(gi)

                # -------- branching on spikes --------
                new_inp, new_init, new_mask, new_origin = [], [], [], []
                for idx in nxt_active:
                    ent_seq = ent_map[idx]
                    if len(ent_seq) <= 2:
                        continue
                    mids = ent_seq[1:-1]
                    if not mids:
                        continue
                    topk = sorted(range(len(mids)), key=lambda i: mids[i], reverse=True)[: self.top_entropy_k]
                    topk = [p + 1 for p in topk]  # shift
                    for pos in topk:
                        if pos in branched[idx]:
                            continue
                        origin = next(s for s, ids in sample_map.items() if idx in ids)
                        if rollouts_per_sample[origin] >= num_samples:
                            break
                        branched[idx].add(pos)
                        for _ in range(self.branch_per_entropy_spike):
                            if rollouts_per_sample[origin] >= num_samples:
                                break
                            cut = len(init_inputs[idx]) + pos
                            new_inp.append(curr_inputs[idx][:cut])
                            new_init.append(curr_inputs[idx][:cut])
                            new_mask.append(masks[idx][:pos])
                            new_origin.append(origin)
                            rollouts_per_sample[origin] += 1
                if new_inp:
                    start = len(curr_inputs)
                    curr_inputs.extend(new_inp)
                    init_inputs.extend(new_init)
                    masks.extend(new_mask)
                    for i, origin in enumerate(new_origin):
                        ni = start + i
                        sample_map.setdefault(origin, []).append(ni)
                        ent_map[ni] = []
                        branched[ni] = set()
                        nxt_active.append(ni)
                active = nxt_active

            # ================= collect =================
            outs_seqs, outs_masks = [], []
            for s in range(bs):
                idxs = sample_map.get(s, [])[:num_samples]
                while len(idxs) < num_samples and idxs:
                    idxs.append(idxs[-1])
                for i in idxs:
                    outs_seqs.append(curr_inputs[i][len(prompt_tok_lists[s]):])
                    outs_masks.append(masks[i])

            pad_seqs, pad_masks = [], []
            for seq, mk in zip(outs_seqs, outs_masks):
                t = torch.tensor(seq)
                t = pad_sequence_to_length(t, self.config.response_length, self.pad_token_id)
                m = torch.tensor(mk)
                m = pad_sequence_to_length(m, self.config.response_length, 0)
                pad_seqs.append(t)
                pad_masks.append(m)
            resp = torch.stack(pad_seqs, 0).to(input_ids.device)
            loss_m = torch.stack(pad_masks, 0).to(input_ids.device)

            ntb = deepcopy(prompts.non_tensor_batch)
            if num_samples > 1 and do_sample:
                input_ids = _repeat_interleave(input_ids, num_samples)
                attention_mask = _repeat_interleave(attention_mask, num_samples)
                position_ids = _repeat_interleave(position_ids, num_samples)
                if ntb:
                    for k, v in ntb.items():
                        if isinstance(v, np.ndarray):
                            ntb[k] = np.repeat(v, num_samples, axis=0)
                        elif isinstance(v, list):
                            ntb[k] = [it for it in v for _ in range(num_samples)]

            seq = torch.cat([input_ids, resp], -1)
            d_pos = torch.arange(1, resp.size(1) + 1, device=position_ids.device).unsqueeze(0).expand(seq.size(0), -1)
            if position_ids.dim() == 3:
                d_pos = d_pos.view(seq.size(0), 1, -1).expand(seq.size(0), position_ids.size(1), -1)
                resp_pos = position_ids[..., -1:].expand(-1, position_ids.size(1), -1) + d_pos
            else:
                resp_pos = position_ids[..., -1:] + d_pos
            final_pos = torch.cat([position_ids, resp_pos], -1)

            resp_att = get_response_mask(response_id=resp, eos_token=eos_id, dtype=attention_mask.dtype)
            final_att = torch.cat([attention_mask, resp_att], -1)
            loss_m = loss_m * resp_att

            batch = TensorDict({
                "prompts": input_ids,
                "responses": resp,
                "input_ids": seq,
                "attention_mask": final_att,
                "loss_mask": loss_m,
                "position_ids": final_pos,
            }, batch_size=seq.size(0))

        if vllm_version in ("0.5.4", "0.6.3") and self.config.free_cache_engine:
            self.inference_engine.free_cache_engine()

        return DataProto(batch=batch, non_tensor_batch=ntb, meta_info=prompts.meta_info)
