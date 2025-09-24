from __future__ import annotations

import re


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
    """固定 <plan>...</plan>，多样化后续思路的 vLLM rollout。"""

    def __init__(self, model_path: str, config: DictConfig, tokenizer, model_hf_config, **kwargs):
        super().__init__(model_path, config, tokenizer, model_hf_config, **kwargs)
        self.tokenizer = tokenizer
        self.initial_rollouts = self.config.get("initial_rollouts", self.config["n"])

    def _extract_plan(self, text: str) -> str:
        """保留 <plan>...</plan>，丢弃后续内容。"""
        m = re.search(r"<plan>.*?</plan>", text, re.DOTALL)
        if m:
            return m.group(0)
        return text

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto, **kwargs) -> DataProto:
        # ---------- init ----------
        if vllm_version in ("0.5.4", "0.6.3") and self.config.free_cache_engine:
            self.inference_engine.init_cache_engine()

        input_ids = prompts.batch["input_ids"]
        attention_mask = prompts.batch["attention_mask"]
        position_ids = prompts.batch["position_ids"]
        eos_id = self.tokenizer.eos_token_id
        bs = input_ids.size(0)

        do_sample = prompts.meta_info.get("do_sample", True)
        num_samples = self.sampling_params.n

        # step1: 生成一个完整 response（只取 n=1）
        with self.update_sampling_params(n=1, detokenize=True):
            outs = self.inference_engine.generate(
                prompt_token_ids=input_ids.tolist(),
                sampling_params=self.sampling_params,
                use_tqdm=False,
            )

        first_texts = [outs[i].outputs[0].text for i in range(bs)]
        plan_texts = [self._extract_plan(t) for t in first_texts]
        plan_tok = [self.tokenizer.encode(t, add_special_tokens=False) for t in plan_texts]

        # step2: 用 <plan> 部分作为 prefix，多次采样
        new_resps, new_masks = [], []
        for i, prefix in enumerate(plan_tok):
            for _ in range(num_samples):
                with self.update_sampling_params(n=1, detokenize=True, stop=self.stop_sequences):
                    out = self.inference_engine.generate(
                        prompt_token_ids=[prefix],
                        sampling_params=self.sampling_params,
                        use_tqdm=False,
                    )[0]
                toks = out.outputs[0].token_ids
                new_resps.append(torch.tensor(toks))
                new_masks.append(torch.ones_like(torch.tensor(toks)))

        # step3: pad + 拼回 Verl 的 batch
        pad_seqs, pad_masks = [], []
        for seq, mk in zip(new_resps, new_masks):
            t = pad_sequence_to_length(seq, self.config.response_length, self.pad_token_id)
            m = pad_sequence_to_length(mk, self.config.response_length, 0)
            pad_seqs.append(t)
            pad_masks.append(m)

        resp = torch.stack(pad_seqs, 0).to(input_ids.device)
        loss_m = torch.stack(pad_masks, 0).to(input_ids.device)

        ntb = deepcopy(prompts.non_tensor_batch)
        if num_samples > 1 and do_sample:
            input_ids = _repeat_interleave(input_ids, num_samples)
            attention_mask = _repeat_interleave(attention_mask, num_samples)
            position_ids = _repeat_interleave(position_ids, num_samples)

        seq = torch.cat([input_ids, resp], -1)
        d_pos = torch.arange(1, resp.size(1) + 1, device=position_ids.device).unsqueeze(0).expand(seq.size(0), -1)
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
