import os, re, json, torch
from typing import List, Dict
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import random

LIMIT_N = 10000
TP_SIZE = 8

BASE = "/scratch/pioneer/jobs/job.2746985.pioneer"
MODEL_PATH = f"{BASE}/qwen3_30b"
OUTPUT_DIR = f"{BASE}/openthought114k_math_rightplan_train"
SFT_JSONL = os.path.join(OUTPUT_DIR, f"openthought114k_math_plan_{LIMIT_N}.jsonl")
ORI_JSONL = os.path.join(OUTPUT_DIR, f"openthought114k_math_ori_{LIMIT_N}.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 1280
TEMPERATURE = 0.2
TOP_P = 0.95
SEED = 42
torch.manual_seed(SEED)
MAX_ASSISTANT_TOKENS = 32768 - 500

PLAN_REGEX = re.compile(r"<plan>([\s\S]*?)</plan>", re.IGNORECASE)

plan_sys = "Your role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into three main sections: Planning, Thought and Solution. In the Planning section, a high-level execution plan is provided for the problem. It consists of plain-language bullet points that describe the overall strategy, decomposition steps, conditional reasoning, and validation checks. No formulas, variables, or calculations are included, using the specified format: <plan> {plan with steps separated with '\n\n'} </plan> Only one <plan> block should appear, and it must come before any other section. In the Thought section, detail your reasoning process using the specified format: <think> {thought with steps separated with '\n\n'} </think> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps, avoid excessive repetition or speculative loops; stop when the reasoning is sufficient to support a reliable conclusion. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: {final formatted, precise, and clear solution} Now, try to solve the following question through the above guidelines:"

def build_messages(problem: str, original_output: str) -> List[Dict[str, str]]:
    sys_prompt = (
        "You are a data augmentation assistant.\n"
        "Task: Return ONLY a high-level execution plan wrapped in <plan>...</plan> "
        "for a problem, aligned with the original solution. The original solution "
        "you receive may include <think> and a final answer; you must not quote or paraphrase it.\n"
        "\n"
        "Alignment rules:\n"
        "- Abstract the solution’s overall approach family, decomposition order, and validation style.\n"
        "- Do not introduce a different method family unless phrased generically (no details, no copying).\n"
        "- The plan must not contradict the original solution’s chosen route; keep it method-consistent.\n"
        "\n"
        "Requirements:\n"
        "1) High-level strategy only: no calculations, no step-by-step derivations.\n"
        "2) Each bullet ≤ 18 words, plain language.\n"
        "3) ABSOLUTELY NO formulas, symbols, variables, or LaTeX/code.\n"
        "   - Ban examples: x, y, n, k, i, j, 6!, x^2, + * / = ≤ ≥ ∑ ∫ ^ % √, \\frac.\n"
        "   - Digits used as math are banned; if needed, write numbers in words.\n"
        "   - EXCEPTIONS: The literal tags <plan> and </plan> are allowed. A leading '- ' is allowed as a bullet marker only.\n"
        "4) Do NOT copy or paraphrase any <think>; IGNORE its wording. You may abstract its strategy category and structure.\n"
        "5) Emphasize approach selection and structure: framing, decomposition/interfaces, invariants/progress, edge cases, validation.\n"
        "6) Include at least one conditional written in words: 'If ... then ...'.\n"
        "7) Include at least one checkpoint/validation bullet.\n"
        "8) Output ONLY the <plan> block. No final answer. No <think>. No text outside <plan>.\n"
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

def insert_plan_block(plan_block: str, orig_output: str) -> str:
    return "<plan>\n" + plan_block.strip() + "\n</plan>\n" + orig_output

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
raw = load_dataset(path=f"{BASE}/openthought-114k/data", cache_dir=BASE)["train"]
print(f"Total raw: {len(raw)}")

def filter_by_token_len(example):
    convs = example.get("conversations", [])
    for turn in convs:
        if turn.get("from") == "assistant":
            assistant_text = turn.get("value", "")
            num_tokens = len(tokenizer(assistant_text, add_special_tokens=False)["input_ids"])
            return num_tokens <= MAX_ASSISTANT_TOKENS
    return False  # 如果没有 assistant 轮次，直接过滤掉

filtered = raw.filter(filter_by_token_len, num_proc=8)
print(f"Total after filter: {len(filtered)}")

all_data = filtered.shuffle(seed=SEED).select(range(LIMIT_N))
print(f"Total after sampling: {len(all_data)}")

# ========= 主流程 =========
with open(SFT_JSONL, "w", encoding="utf-8") as f_sft, open(ORI_JSONL, "w", encoding="utf-8") as f_ori:
    for step_idx, rows in enumerate(batchify(all_data, BATCH_SIZE)):
        prompt_texts, io_cache = [], []

        for ex in rows:
            system_msg = ex["system"]
            convs = ex["conversations"]

            problem = None
            assistant = None
            for turn in convs:
                if turn["from"] == "user":
                    problem = turn["value"]
                elif turn["from"] == "assistant":
                    assistant = turn["value"]

            assert problem and assistant

            assistant = assistant.replace("<|begin_of_thought|>", "<think>")
            assistant = assistant.replace("<|end_of_thought|>", "</think>")
            assistant = assistant.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")

            msgs = build_messages(problem, assistant)
            prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

            prompt_texts.append(prompt)
            io_cache.append((system_msg, problem, assistant))

        results = llm.generate(prompt_texts, sampling_params=sampling)
        texts = [r.outputs[0].text for r in results]

        for plan_text, (system_msg, problem, assistant) in zip(texts, io_cache):
            plan_block = postprocess_plan(plan_text)
            new_output = insert_plan_block(plan_block, assistant)

            conv_ori = [
                {"from": "human", "value": problem},
                {"from": "gpt", "value": assistant},
            ]

            conv_sft = [
                {"from": "human", "value": problem},
                {"from": "gpt", "value": new_output},
            ]

            f_ori.write(json.dumps({"conversations": conv_ori, "system": system_msg}, ensure_ascii=False) + "\n")
            f_sft.write(json.dumps({"conversations": conv_sft, "system": plan_sys}, ensure_ascii=False) + "\n")

        if (step_idx + 1) % 50 == 0:
            print(f"Processed {(step_idx + 1) * BATCH_SIZE}/{len(all_data)}")

print(f"[OK] Plan-augmented JSONL saved to: {SFT_JSONL}")
print(f"[OK] Original JSONL saved to: {ORI_JSONL}")
print("Done.")
