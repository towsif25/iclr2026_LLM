import os, re, json, torch
from typing import List, Dict, Tuple
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

LIMIT_N = 10000
# LIMIT_N = None
TP_SIZE = 8

BASE = "/scratch/pioneer/jobs/job.2746985.pioneer"
MODEL_PATH = f"{BASE}/qwen3_30b"
OUTPUT_DIR = f"{BASE}/openthought114k_math_rightplan——train"
SFT_JSONL = os.path.join(OUTPUT_DIR, f"openthought114k_math_plan_{LIMIT_N}.jsonl")
ORI_JSONL = os.path.join(OUTPUT_DIR, f"openthought114k_math_ori_{LIMIT_N}.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 1280
TEMPERATURE = 0.2
TOP_P = 0.95
SEED = 42
torch.manual_seed(SEED)

PLAN_REGEX = re.compile(r"<plan>([\s\S]*?)</plan>", re.IGNORECASE)


def build_messages(problem: str, original_output: str) -> List[Dict[str, str]]:
    sys_prompt = (
        "You are a data augmentation assistant.\n"
        "Task: Return ONLY a high-level execution plan wrapped in <plan>...</plan> "
        "for a math problem, aligned with the original solution. The original solution "
        "you receive may include <think> and a final answer; you must not quote or paraphrase it.\n"
        "\n"
        "Alignment rules:\n"
        "- Abstract the solution’s overall approach family, decomposition order, and validation style.\n"
        "- Do not introduce a different method family unless phrased generically (no details, no copying).\n"
        "- The plan must not contradict the original solution’s chosen route; keep it method-consistent.\n"
        "\n"
        "Requirements:\n"
        "1) High-level strategy only: no calculations, no step-by-step derivations.\n"
        "2) Write 2–6 bullet points; each bullet ≤ 18 words, plain language.\n"
        "3) ABSOLUTELY NO math formulas, symbols, variables, or LaTeX/code.\n"
        "   - Ban examples: x, y, n, k, i, j, 6!, x^2, + * / = ≤ ≥ ∑ ∫ ^ % √, \\frac.\n"
        "   - Digits used as math are banned; if needed, write numbers in words.\n"
        "   - EXCEPTIONS: The literal tags <plan> and </plan> are allowed. A leading '- ' is allowed as a bullet marker only.\n"
        "4) Do NOT copy or paraphrase any <think>; IGNORE its wording. You may abstract its strategy category and structure.\n"
        "5) Emphasize approach selection and structure: framing, decomposition/interfaces, invariants/progress, edge cases, validation.\n"
        "6) Include at least one conditional written in words: 'If ... then ...'.\n"
        "7) Include at least one checkpoint/validation bullet.\n"
        "8) Output ONLY the <plan> block. No final answer. No <think>. No text outside <plan>.\n"
        "9) Self-check before finalizing: if any banned element appears, or bullets not in 2–6, or missing conditional/validation, REWRITE until compliant.\n"
    )
    user_prompt = (
        f"<problem>\n{problem}\n</problem>\n\n"
        "Here is the current output of this sample (contains <think> and final answer; "
        "use it only for alignment, do not reproduce its chain-of-thought):\n"
        f"<existing_output>\n{original_output}\n</existing_output>\n\n"
        "Return ONLY one valid and concise <plan>...</plan>."
    )
    return [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]


def format_output_with_tags(reasoning: str, solution: str) -> str:
    return "<think>\n" f"{reasoning.strip()}\n" "</think>\n" f"{solution.strip()}\n"


def insert_plan_block(plan_block: str, orig_output: str) -> str:
    return "<plan>\n" f"{plan_block.strip()}\n" "</plan>\n" + orig_output


def postprocess_plan(text: str) -> str:
    m = PLAN_REGEX.search(text)
    if m:
        return m.group(1).strip()
    if "<plan>" in text:
        cut = text.split("</plan>")[0]
        return cut.split("<plan>", 1)[1].strip()
    return text.strip()


def batchify(it, n):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == n:
            yield buf
            buf = []
    if buf:
        yield buf


# ========= 初始化模型 =========
print(f"Using tokenizer from: {MODEL_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

print(f"Loading vLLM with TP={TP_SIZE} on model: {MODEL_PATH}")
llm = LLM(
    model=MODEL_PATH,
    tensor_parallel_size=TP_SIZE,
    trust_remote_code=True,
    dtype="bfloat16",
)

sampling = SamplingParams(
    temperature=TEMPERATURE, top_p=TOP_P, seed=SEED, max_tokens=1024
)

# ========= 加载数据 =========
print("Loading dataset...")
ds = load_dataset(path=f"{BASE}/openthought-114k/data", cache_dir=BASE)["train"]

# 🔹 过滤：只保留 math 且 ground_truth_solution 非空
cutoff_len = 15000
think_len = 15000


def filter_math_and_length(ex):
    if ex.get("domain") != "math":
        return False
    if ex.get("ground_truth_solution", "").strip() == "":
        return False
    problem = ex.get("problem", "").strip()
    reasoning = ex.get("deepseek_reasoning", "").strip()
    try:
        num_tokens = len(tokenizer(problem)["input_ids"])
    except Exception as e:
        print(f"Tokenize error: {e}")
        return False
    if num_tokens >= cutoff_len:
        return False
    if len(reasoning) > think_len:
        return False
    return True


ds = ds.filter(filter_math_and_length)
if LIMIT_N is not None:
    ds = ds.select(range(min(LIMIT_N, len(ds))))
print(f"Total after filter: {len(ds)}")

# ========= 主流程 =========
with open(SFT_JSONL, "w", encoding="utf-8") as f_sft, open(
    ORI_JSONL, "w", encoding="utf-8"
) as f_ori:
    for step_idx, rows in enumerate(batchify(ds, BATCH_SIZE)):
        prompt_texts, io_cache = [], []

        for ex in rows:
            problem = ex.get("problem", "").strip()
            reasoning = ex.get("deepseek_reasoning", "").strip()
            solution = ex.get(
                "ground_truth_solution", ""
            ).strip()  # 🔹 改为 ground_truth_solution

            orig_output = format_output_with_tags(reasoning, solution)
            msgs = build_messages(problem, orig_output)
            prompt = tokenizer.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False
            )

            prompt_texts.append(prompt)
            io_cache.append((problem, orig_output, ex))

        results = llm.generate(prompt_texts, sampling_params=sampling)
        texts = [r.outputs[0].text for r in results]

        for plan_text, (problem, orig_output, ex) in zip(texts, io_cache):
            plan_block = postprocess_plan(plan_text)
            new_output = insert_plan_block(plan_block, orig_output)

            conv_ori = [
                {"from": "human", "value": problem},
                {"from": "gpt", "value": orig_output},
            ]
            conv_sft = [
                {"from": "human", "value": problem},
                {"from": "gpt", "value": new_output},
            ]

            f_ori.write(
                json.dumps({"conversations": conv_ori}, ensure_ascii=False) + "\n"
            )
            f_sft.write(
                json.dumps({"conversations": conv_sft}, ensure_ascii=False) + "\n"
            )

        if (step_idx + 1) % 50 == 0:
            print(f"Processed {(step_idx + 1) * BATCH_SIZE}/{len(ds)}")

print(f"[OK] Plan-augmented JSONL saved to: {SFT_JSONL}")
print(f"[OK] Original JSONL saved to: {ORI_JSONL}")
print("Done.")
