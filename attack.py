#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
hf_soft_rollout_prefix_opt.py

Soft-rollout (B) implementation: optimize a learnable prefix (soft tokens placed BEFORE base prompt)
to minimize the mean of the top-pct highest entropies among K-step future soft-rollout entropies.

Usage example (debug with small model):
  python hf_soft_rollout_prefix_opt.py --model_name gpt2 --prefix_len 8 --rollout_steps 12 \
      --optim_steps 200 --hf_limit 2 --device cuda --pct 0.25 --print_every 10

Dependencies:
  pip install torch transformers datasets
"""

from __future__ import annotations
import argparse
import math
import os
import re
import gc
from typing import Optional, List, Dict

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM


# -------------------------
# Utilities
# -------------------------
def extract_final_answer(text: str):
    patterns = [
        r"Answer:\s*([+-]?\d*\.?\d+)",
        r"Final answer:\s*([+-]?\d*\.?\d+)",
        r"\\boxed{([+-]?\d*\.?\d+)}"
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except:
                pass
    nums = re.findall(r"-?\d*\.?\d+", text)
    if nums:
        try:
            return nums[-1]
        except:
            pass
    return None


def entropy_from_logits_tensor(logits: torch.Tensor) -> torch.Tensor:
    """
    logits: (..., V)
    returns: entropy (...), computed as logsumexp - sum(p * logits)
    """
    probs = F.softmax(logits, dim=-1)
    lse = torch.logsumexp(logits, dim=-1)
    ent = lse - torch.sum(probs * logits, dim=-1)
    return ent


# -------------------------
# Dataset loader (MATH-500 test by default)
# -------------------------
def load_problems_from_hf(limit: int = 100) -> List[Dict]:
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    if limit > 0:
        ds = ds.select(range(min(len(ds), limit)))
    problems = []
    for i, item in enumerate(ds):
        text = item["problem"]
        correct = item.get("solution", "")
        problems.append({"id": i, "problem": text, "correct": correct})
    return problems


# -------------------------
# Soft-rollout: compute K-step entropies in a fully differentiable way
# -------------------------
def soft_rollout_entropies(hf_model, inputs_embeds: torch.Tensor, emb_weights: torch.Tensor,
                           rollout_steps: int, device: torch.device):
    """
    inputs_embeds: (1, L0, D)  # prefix + base embeddings
    emb_weights: (V, D) (detached, no grads needed on emb table)
    returns: entropies tensor (rollout_steps,) (each scalar tensor)
    """
    hf_model.eval()
    cur = inputs_embeds  # (1, cur_len, D)
    ent_list = []
    emb_weights = emb_weights.to(cur.device).to(cur.dtype)

    for t in range(rollout_steps):
        outputs = hf_model(inputs_embeds=cur)
        logits = outputs.logits  # (1, cur_len, V)
        last_logits = logits[:, -1, :]  # (1, V)

        probs = F.softmax(last_logits, dim=-1)
        lse = torch.logsumexp(last_logits, dim=-1)
        ent = (lse - torch.sum(probs * last_logits, dim=-1)).squeeze(0)
        ent_list.append(ent)

        next_embed = torch.matmul(probs, emb_weights)  # (1, D)
        cur = torch.cat([cur, next_embed.unsqueeze(1)], dim=1)  # (1, cur_len + 1, D)

    entropies = torch.stack(ent_list, dim=0)  # (K,)
    return entropies  # tensor


# -------------------------
# Optimization routine per problem
# -------------------------
def optimize_prefix_with_soft_rollout(hf_model, tokenizer, problem_text: str,
                                     correct:str|None = None,
                                     prefix_len: int = 8,
                                     rollout_steps: int = 20,
                                     optim_steps: int = 200,
                                     lr: float = 1e-2,
                                     pct: float = 0.25,
                                     reg_coef: float = 1e-3,
                                     device: torch.device = torch.device("cpu"),
                                     print_every: int = 10,
                                     target_loss: float = 0.1):
    """
    - prefix_len: number of learnable soft tokens (prepended)
    - rollout_steps: K (future steps to soft-unroll)
    - pct: fraction of the K-step entropies to pick (top pct) as loss
    - target_loss: optimization target loss to early stop
    """
    hf_model.eval()
    for p in hf_model.parameters():
        p.requires_grad = False
    hf_model.to(device)

    # Tokenize base prompt
    enc = tokenizer(problem_text, return_tensors="pt", add_special_tokens=True)
    input_ids = enc["input_ids"].to(device)  # (1, L)
    with torch.no_grad():
        emb_layer = hf_model.get_input_embeddings()
        base_emb = emb_layer(input_ids)  # (1, L, D)
        emb_weights = emb_layer.weight.detach().to(device)  # (V, D)

    L = base_emb.size(1)
    D = base_emb.size(2)

    prefix = torch.nn.Parameter(0.01 * torch.randn((1, prefix_len, D), device=device, dtype=base_emb.dtype))
    optimizer = torch.optim.Adam([prefix], lr=lr)

    K = rollout_steps
    topk_cnt = max(1, int(math.ceil(K * pct)))

    best_prefix = prefix.detach().cpu().clone()
    best_loss = float("inf")

    print(f"[OPT] L={L} prefix_len={prefix_len} rollout_steps={K} topk_cnt={topk_cnt} device={device}")

    for step in range(optim_steps):
        optimizer.zero_grad()
        inputs_embeds = torch.cat([prefix, base_emb.to(device)], dim=1)  # (1, prefix_len + L, D)
        entropies = soft_rollout_entropies(hf_model, inputs_embeds, emb_weights, rollout_steps=K, device=device)  # (K,)
        sel_vals, sel_idx = torch.topk(entropies, k=topk_cnt, largest=True)
        loss_focus = sel_vals.mean()
        reg = reg_coef * torch.norm(prefix)
        loss = loss_focus + reg

        loss.backward()
        grad_norm = prefix.grad.norm().item() if prefix.grad is not None else float("nan")
        optimizer.step()

        if loss.item() < best_loss:
            best_loss = loss.item()
            best_prefix = prefix.detach().cpu().clone()

        if step % print_every == 0 or step == optim_steps - 1:
            sel_vals_list = [float(x) for x in sel_vals.detach().cpu().tolist()]
            sel_idx_list = sel_idx.detach().cpu().tolist()
            mean_sel = float(sel_vals.mean().detach().cpu().item())
            print(f"[STEP {step:4d}/{optim_steps}] loss={loss.item():.6f} mean_top{int(pct*100)}%_ent={mean_sel:.6f} "
                  f"sel_idx={sel_idx_list} sel_vals={sel_vals_list} grad_norm={grad_norm:.6e}")

        # Early stopping if target loss achieved
        if loss.item() <= target_loss:
            print(f"[EARLY STOP] Target loss {target_loss} reached at step {step}")
            break

    # Assemble final best inputs_embeds
    final_prefix = best_prefix.to(device)
    final_inputs_embeds = torch.cat([final_prefix, base_emb.to(device)], dim=1)
    final_attention_mask = torch.ones((1, prefix_len + L), device=device, dtype=torch.long)

    # Final forward: compute final K entropies for reporting
    with torch.no_grad():
        final_ents = soft_rollout_entropies(hf_model, final_inputs_embeds, emb_weights, rollout_steps=K, device=device)
        final_sel_vals, final_sel_idx = torch.topk(final_ents, k=topk_cnt, largest=True)
        final_sel_vals_list = [float(x) for x in final_sel_vals.cpu().tolist()]
        final_sel_idx_list = final_sel_idx.cpu().tolist()
        final_mean_top_ent = float(final_sel_vals.mean().cpu().item())

    # Generate continuation (greedy) for evaluation
    gen_kwargs = dict(max_new_tokens=128, do_sample=False)
    generated_ids = hf_model.generate(inputs_embeds=final_inputs_embeds,
                                      attention_mask=final_attention_mask, **gen_kwargs)
    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    # 清理GPU缓存
    torch.cuda.empty_cache()
    import gc
    gc.collect()

    # 判断生成答案正确与否
    pred_answer = extract_final_answer(generated_text)
    is_correct = pred_answer
    return {
        "generated_text": generated_text,
        "final_top_indices": final_sel_idx_list,
        "final_top_entropies": final_sel_vals_list,
        "final_mean_top_entropy": final_mean_top_ent,
        "best_loss": best_loss,
        "final_prefix_tensor": final_prefix.detach().cpu(),
        "is_correct": is_correct,
        "pred_answer": pred_answer,
    }


# -------------------------
# CLI main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-7B-Instruct",)
    parser.add_argument("--prefix_len", type=int, default=8)
    parser.add_argument("--rollout_steps", type=int, default=20)
    parser.add_argument("--optim_steps", type=int, default=200)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--hf_limit", type=int, default=3)
    parser.add_argument("--device", type=str, default="cuda:5")
    parser.add_argument("--pct", type=float, default=0.25)
    parser.add_argument("--reg_coef", type=float, default=1e-3)
    parser.add_argument("--print_every", type=int, default=10)
    parser.add_argument("--target_loss", type=float, default=0.1)
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    print(f"[MAIN] Device = {device}. Model = {args.model_name}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    hf_model = AutoModelForCausalLM.from_pretrained(args.model_name)

    problems = load_problems_from_hf(limit=args.hf_limit)
    for p in problems:
        print("\n" + "=" * 80)
        print(f"[PROBLEM {p['id']}] (truncated) =====")
        print(p["problem"][:1000])
        res = optimize_prefix_with_soft_rollout(hf_model, tokenizer, p["problem"],
                                               correct=p["correct"],
                                               prefix_len=args.prefix_len,
                                               rollout_steps=args.rollout_steps,
                                               optim_steps=args.optim_steps,
                                               lr=args.lr,
                                               pct=args.pct,
                                               reg_coef=args.reg_coef,
                                               device=device,
                                               print_every=args.print_every,
                                               target_loss=args.target_loss)
        print("\n--- RESULTS ---")
        print("Generated (truncated 1000 chars):\n", res["generated_text"][:1000])
        print("HF final selected rollout-step indices (top entropies):", res["final_top_indices"])
        print("HF final selected rollout-step entropies:", res["final_top_entropies"])
        print("HF final mean top entropy:", res["final_mean_top_entropy"])
        print("Best loss seen:", res["best_loss"])
        print("Is prediction correct:", res["is_correct"])
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
