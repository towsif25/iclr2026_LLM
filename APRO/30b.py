import os, re, json, torch
from typing import List, Dict
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import random

LIMIT_N = 10
TP_SIZE = 8

BASE = "/scratch/pioneer/jobs/job.2746985.pioneer"
MODEL_PATH = f"{BASE}/qwen3_30b"
OUTPUT_DIR = f"{BASE}/30b_train"
SFT_JSONL = os.path.join(OUTPUT_DIR, f"30b_math_plan_{LIMIT_N}.jsonl")
ORI_JSONL = os.path.join(OUTPUT_DIR, f"openthought-114k.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

BATCH_SIZE = 5000
TEMPERATURE = 0.7
TOP_P = 0.95
SEED = 42

PLAN_REGEX = re.compile(r"<plan>([\s\S]*?)</plan>", re.IGNORECASE)


plan_sys = "Your role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into three main sections: Planning, Thought and Solution. In the Planning section, a high-level execution plan is provided for the problem. It consists of plain-language bullet points that describe the overall strategy, decomposition steps, conditional reasoning, and validation checks. No formulas, variables, or calculations are included, using the specified format: <plan> {plan with steps separated with '\n\n'} </plan> Only one <plan> block should appear, and it must come before any other section. In the Thought section, detail your reasoning process using the specified format: <think> {thought with steps separated with '\n\n'} </think> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps, avoid excessive repetition or speculative loops; stop when the reasoning is sufficient to support a reliable conclusion. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: {final formatted, precise, and clear solution} Now, try to solve the following question through the above guidelines:"


def build_messages(problem: str) -> List[Dict[str, str]]:
    user_prompt = """Begin by outlining a high-level plan wrapped in <plan></plan> tags.  
- This plan should capture only the major phases, strategic choices, and conditional branches.  
- Avoid low-level steps, calculations, or detailed reasoning here.

Next, reason step by step within <think></think>.  
- During reasoning, critically evaluate the initial plan. If you find any errors, inconsistencies, or improvements needed, revise your plan mentally and continue reasoning based on the revised plan.  
- Explicitly state if you are revising the plan and describe the changes.  
- This is your detailed chain-of-thought: work through assumptions, intermediate steps, and logical derivations until the solution is reached.  


Finally, provide the final answer enclosed within \boxed{}.  

Format (in this order):

<plan>
- Define the objective and main success criteria.
- Identify the major phases of solving the problem.
- Include IF/THEN branches for critical decision points.
- Note assumptions or constraints at a strategic level.
</plan>

<think>
Step-by-step reasoning (Chain of Thought): carefully expand how the solution is derived.
</think>

"""

    return [
        {"role": "system", "content": plan_sys}, 
        {"role": "user", "content": problem},
    ]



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
    temperature=TEMPERATURE, top_p=TOP_P, seed=SEED, max_tokens=2048
)

# ========= 加载数据 =========
print("Loading dataset...")
raw = load_dataset(path=f"{BASE}/openthought-114k/data", cache_dir=BASE)["train"]
all_data = raw.shuffle(seed=SEED).select(range(LIMIT_N))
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

            msgs = build_messages(problem)
            prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)

            prompt_texts.append(prompt)
            io_cache.append((system_msg, problem, assistant))

        results = llm.generate(prompt_texts, sampling_params=sampling)
        texts = [r.outputs[0].text for r in results]

        for plan_text, (system_msg, problem, assistant) in zip(texts, io_cache):
            

            conv_sft = [
                {"from": "human", "value": problem},
                {"from": "gpt", "value": plan_text},
            ]

            f_sft.write(json.dumps({"conversations": conv_sft}, ensure_ascii=False) + "\n")

        if (step_idx + 1) % 50 == 0:
            print(f"Processed {(step_idx + 1) * BATCH_SIZE}/{len(all_data)}")

print(f"[OK] Plan-augmented JSONL saved to: {SFT_JSONL}")
print(f"[OK] Original JSONL saved to: {ORI_JSONL}")
print("Done.")
