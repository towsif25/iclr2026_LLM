import asyncio
import aiohttp
import argparse
import math
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from datasets import Dataset
from datasets import load_dataset

from transformers import AutoTokenizer
from tqdm.asyncio import tqdm_asyncio

def extract_final_answer(text: str) -> Optional[float]:
    patterns = [
        r"Answer:\s*([+-]?\d*\.?\d+)",
        r"Final answer:\s*([+-]?\d*\.?\d+)",
        r"=\s*([+-]?\d*\.?\d+)(?=\s*$)",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            try:
                return float(m.group(1))
            except Exception:
                pass
    nums = re.findall(r"-?\d*\.?\d+", text)
    if nums:
        try:
            return float(nums[-1])
        except Exception:
            pass
    return None


def softmax_from_logprobs(logprobs: List[float]) -> List[float]:
    """Convert (possibly very negative) logprobs to a normalized probability list.

    We subtract the max for numerical stability.
    """
    if not logprobs:
        return []
    m = max(logprobs)
    exps = [math.exp(lp - m) for lp in logprobs]
    z = sum(exps)
    if z <= 0:
        return [0.0 for _ in exps]
    return [e / z for e in exps]


def approx_entropy_from_top_logprobs(
    chosen_logprob: float,
    top_alternatives: List[float],
) -> float:
    """Approximate entropy using chosen token + top-K alternative logprobs.

    Parameters
    ----------
    chosen_logprob: log p(token_chosen)
    top_alternatives: list of log p(token_k) for K alternatives (should NOT include the chosen token).

    Returns
    -------
    float entropy estimate in nats.
    """
    # Combine chosen + alternatives
    all_lps = [chosen_logprob] + top_alternatives
    probs = [math.exp(lp) for lp in all_lps]
    mass = sum(probs)
    mass = min(max(mass, 0.0), 1.0)  # clip to [0,1]
    # Add the remaining probability bucket
    p_rest = max(0.0, 1.0 - mass)
    probs.append(p_rest)
    # Guard: log(0) => 0 contribution
    H = 0.0
    for p in probs:
        if p > 0:
            H -= p * math.log(p)
    return H


def approx_entropy_binary(chosen_logprob: float) -> float:
    """Fallback: assume a binary distribution with p and 1-p for entropy.
    This is a very rough lower bound; prefer top-K.
    """
    p = math.exp(chosen_logprob)
    p = min(max(p, 0.0), 1.0)
    H = 0.0
    if p > 0:
        H -= p * math.log(p)
    q = 1.0 - p
    if q > 0:
        H -= q * math.log(q)
    return H


# ---------------------------
# vLLM client helpers
# ---------------------------

class vLLMClient:
    def __init__(self, base_url: str, api_key: Optional[str] = None):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "EMPTY")

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

    async def generate(
        self,
        session: aiohttp.ClientSession,
        prompt: str,
        model_name: str,
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_logprobs: int,
        stream: bool = False,
    ) -> Dict[str, Any]:
        url = f"{self.base_url}/v1/completions"
        payload: Dict[str, Any] = {
            "model": model_name,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": top_logprobs,  # vLLM uses logprobs parameter
            "stream": stream,
        }
        async with session.post(url, json=payload, headers=self._headers()) as resp:
            resp.raise_for_status()
            return await resp.json()


def parse_logprob_entries(resp: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Parse per-token logprob entries from vLLM OpenAI-compatible response.

    Returns list of token entries; each entry should contain at least:
      - 'logprob': float for the chosen token
      - optionally 'token' (str) or 'token_id' (int)
      - optionally 'top_logprobs': List[{'logprob': float, 'token'/'token_id': ...}, ...]
    """
    # vLLM OpenAI-compatible format: choices[0]["logprobs"]["tokens"]
    choices = resp.get("choices", [])
    if not choices:
        return []
    
    logprobs_obj = choices[0].get("logprobs")
    if not logprobs_obj:
        return []
    
    # vLLM format has tokens, token_logprobs, top_logprobs arrays
    tokens = logprobs_obj.get("tokens", [])
    token_logprobs = logprobs_obj.get("token_logprobs", [])
    top_logprobs_list = logprobs_obj.get("top_logprobs", [])
    
    entries = []
    for i in range(len(tokens)):
        entry = {
            "token": tokens[i] if i < len(tokens) else "",
            "logprob": token_logprobs[i] if i < len(token_logprobs) else float("nan"),
        }
        
        # Add top_logprobs if available
        if i < len(top_logprobs_list) and top_logprobs_list[i]:
            top_probs = []
            for token_text, logprob in top_logprobs_list[i].items():
                if token_text != tokens[i]:  # Exclude the chosen token
                    top_probs.append({"token": token_text, "logprob": logprob})
            entry["top_logprobs"] = top_probs
        
        entries.append(entry)
    
    return entries


def token_text_from_entry(entry: Dict[str, Any], tokenizer=None) -> str:
    tok = entry.get("token")
    if isinstance(tok, str):
        return tok
    tid = entry.get("token_id")
    if tokenizer is not None and isinstance(tid, int):
        try:
            return tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            pass
    return ""


def entropy_from_entries(entries: List[Dict[str, Any]]) -> Tuple[List[float], List[str]]:
    """Compute per-position entropy approximations from logprob entries."""
    entropies: List[float] = []
    tokens: List[str] = []
    for e in entries:
        chosen_lp = float(e.get("logprob", float("nan")))
        if math.isnan(chosen_lp):
            entropies.append(float("nan"))
            tokens.append(token_text_from_entry(e))
            continue
        top_list = e.get("top_logprobs") or []
        alt_lps: List[float] = []
        for t in top_list:
            lpv = t.get("logprob")
            if lpv is None:
                continue
            alt_lps.append(float(lpv))
        if alt_lps:
            H = approx_entropy_from_top_logprobs(chosen_lp, alt_lps)
        else:
            H = approx_entropy_binary(chosen_lp)
        entropies.append(H)
        tokens.append(token_text_from_entry(e))
    return entropies, tokens


# ---------------------------
# Main task logic
# ---------------------------

PROMPT_TMPL = (
    "{problem}"
)

async def analyze_once(
    client: vLLMClient,
    session: aiohttp.ClientSession,
    tokenizer,
    problem: str,
    correct_answer: float,
    model_name: str,
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_logprobs: int,
) -> Dict[str, Any]:
    prompt = PROMPT_TMPL.format(problem=problem)
    resp = await client.generate(
        session=session,
        prompt=prompt,
        model_name=model_name,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_logprobs=top_logprobs,
    )
    
    # Extract generated text from vLLM response
    text = ""
    choices = resp.get("choices", [])
    if choices:
        text = choices[0].get("text", "")
    
    pred = extract_final_answer(text)
    is_correct = pred is not None and abs(pred - correct_answer) < 1e-2

    entries = parse_logprob_entries(resp)
    entropies, token_texts = entropy_from_entries(entries)
    mean_entropy = float(np.nanmean(entropies)) if entropies else float("nan")
    sum_entropy = float(np.nansum(entropies)) if entropies else float("nan")

    token_df = pd.DataFrame({
        "token_text": token_texts,
        "entropy": entropies,
    })

    return {
        "generated_text": text,
        "predicted_answer": pred,
        "is_correct": is_correct,
        "mean_entropy": mean_entropy,
        "sum_entropy": sum_entropy,
        "token_df": token_df,
    }


async def worker(
    sem: asyncio.Semaphore,
    client: vLLMClient,
    session: aiohttp.ClientSession,
    tokenizer,
    job: Tuple[int, int, str, float],
    cfg,
    summary_rows: List[Dict[str, Any]],
    token_rows: List[pd.DataFrame],
    pbar,
):
    problem_id, sample_idx, problem, correct = job
    async with sem:
        try:
            res = await analyze_once(
                client, session, tokenizer, problem, correct, cfg.model_name,
                cfg.max_tokens, cfg.temperature, cfg.top_p, cfg.top_logprobs,
            )
        except Exception as e:
            # record a failed sample with NaNs
            res = {
                "generated_text": f"<ERROR: {e}>",
                "predicted_answer": None,
                "is_correct": False,
                "mean_entropy": float("nan"),
                "sum_entropy": float("nan"),
                "token_df": pd.DataFrame(columns=["token_text", "entropy"]),
            }
        summary_rows.append({
            "problem_id": problem_id,
            "sample_idx": sample_idx,
            "is_correct": res["is_correct"],
            "mean_entropy": res["mean_entropy"],
            "sum_entropy": res["sum_entropy"],
            "predicted_answer": res["predicted_answer"],
        })
        df = res["token_df"].copy()
        df["problem_id"] = problem_id
        df["sample_idx"] = sample_idx
        df["is_correct"] = res["is_correct"]
        token_rows.append(df)
        pbar.update(1)


async def run(cfg):
    # Optional tokenizer for decoding token ids in logprobs if text is absent
    tokenizer = None
    if cfg.model_name:
        tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
        dataset = load_dataset("HuggingFaceH4/MATH-500")
    if cfg.limit > 0:
        dataset = dataset.select(range(min(cfg.limit, len(dataset))))

    # build jobs list (problem, repeated args.samples)
    jobs: List[Tuple[int, int, str, float]] = []
    for idx, item in enumerate(dataset):
        correct = extract_final_answer(item["solution"])  # dataset solution is text
        if correct is None:
            continue
        for s in range(cfg.samples):
            jobs.append((idx, s, item["problem"], correct))

    client = vLLMClient(cfg.server)
    connector = aiohttp.TCPConnector(limit=None)
    timeout = aiohttp.ClientTimeout(total=None)
    sem = asyncio.Semaphore(cfg.concurrency)
    summary_rows: List[Dict[str, Any]] = []
    token_rows: List[pd.DataFrame] = []

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # tqdm over total jobs
        with tqdm_asyncio(total=len(jobs), desc="Running", ncols=100) as pbar:
            tasks = [
                asyncio.create_task(worker(sem, client, session, tokenizer, job, cfg, summary_rows, token_rows, pbar))
                for job in jobs
            ]
            await asyncio.gather(*tasks)

    # Aggregate and save
    summary_df = pd.DataFrame(summary_rows)
    token_df = pd.concat(token_rows, ignore_index=True) if token_rows else pd.DataFrame()

    timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    summary_file = f"entropy_summary_{cfg.limit}problems_{timestamp}.csv"
    token_file = f"entropy_tokens_{cfg.limit}problems_{timestamp}.csv"
    summary_df.to_csv(summary_file, index=False)
    token_df.to_csv(token_file, index=False)

    # Print stats
    total_samples = len(summary_df)
    total_correct = int(summary_df["is_correct"].sum()) if total_samples else 0
    overall_acc = total_correct / total_samples if total_samples else 0.0

    print("\n==============================")
    print("Final Results")
    print("==============================")
    print(f"Total samples: {total_samples}")
    print(f"Correct: {total_correct}")
    print(f"Overall accuracy: {overall_acc:.1%}")

    if total_samples:
        stats = summary_df.groupby("is_correct")["mean_entropy"].agg(["mean", "std", "count"]).fillna(0.0)
        print("\nEntropy by correctness:")
        for ok, row in stats.iterrows():
            label = "✓ Correct" if ok else "✗ Wrong"
            print(f"  {label:<9} mean={row['mean']:.4f} std={row['std']:.4f} n={int(row['count'])}")
        if True in stats.index and False in stats.index:
            diff = stats.loc[False, "mean"] - stats.loc[True, "mean"]
            print(f"\nDelta(mean entropy wrong - correct): {diff:.4f}")

        mean_e = float(summary_df["mean_entropy"].mean())
        std_e = float(summary_df["mean_entropy"].std())
        print("\nSuggested thresholds (nats):")
        print(f"  base:    {mean_e:.3f}")
        print(f"  high:    {mean_e + 0.5*std_e:.3f}")
        print(f"  veryHigh:{mean_e + 1.0*std_e:.3f}")

    print("\nSaved:")
    print(f"  - {summary_file}")
    print(f"  - {token_file}")


def main():
    p = argparse.ArgumentParser(description="Math entropy analysis via vLLM")
    p.add_argument("--server", type=str, default="http://127.0.0.1:8000", help="vLLM server base URL, e.g. http://127.0.0.1:8000")
    p.add_argument("--model-name", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="Model name as registered in vLLM server")
    p.add_argument("--limit", type=int, default=30, help="Number of problems to analyze")
    p.add_argument("--samples", type=int, default=5, help="Samples per problem")
    p.add_argument("--concurrency", type=int, default=128, help="Max in-flight requests")
    p.add_argument("--max-tokens", type=int, default=500, help="Max tokens to generate")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--top-logprobs", type=int, default=50, help="Top-K alternatives to return per token (higher = better entropy approx, more VRAM)")
    cfg = p.parse_args()

    print("Config:")
    for k, v in vars(cfg).items():
        print(f"  {k}: {v}")

    asyncio.run(run(cfg))


if __name__ == "__main__":
    main()
