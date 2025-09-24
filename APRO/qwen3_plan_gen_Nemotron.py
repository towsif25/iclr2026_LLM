import os, re, json, torch
from typing import List, Dict
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# ====== 并行/环境参数 ======
TP_SIZE     = 8  # 张量并行（8张 H200）

# ========= 手动指定路径（不使用任何环境变量） =========
BASE        = "/scratch/pioneer/jobs/job.2746985.pioneer"
MODEL_PATH  = f"{BASE}/qwen3_30b"                 # 本地 Qwen3-30B-A3B-Instruct
OUTPUT_DIR  = f"{BASE}/math"
SFT_JSONL   = os.path.join(OUTPUT_DIR, f"sharegpt_out.jsonl")

for d in [OUTPUT_DIR, os.path.dirname(SFT_JSONL)]:
    os.makedirs(d, exist_ok=True)

# ========= 其他可调参数 =========
MODEL_NAME_OR_PATH = MODEL_PATH         # 走本地
BATCH_SIZE   = 1280                       
TEMPERATURE  = 0.2
TOP_P        = 0.95
SEED         = 42

torch.manual_seed(SEED)

# ========= 正则 & 小工具 =========
PLAN_REGEX       = re.compile(r"<plan>([\s\S]*?)</plan>", re.IGNORECASE)
THINK_TAG_REGEX  = re.compile(r"\s*<think>", re.IGNORECASE)

def extract_user_prompt(msgs: List[Dict[str, str]]) -> str:
    return "\n\n".join([m.get("content","") for m in msgs if m.get("role")=="user"]).strip()

def build_messages(problem: str, original_output: str) -> List[Dict[str, str]]:
    sys_prompt = (
        "You are a data augmentation assistant. Task: prepend a high-level execution plan "
        "in <plan>...</plan> for a math problem whose existing solution contains <think> and the final answer.\n"
        "Requirements:\n"
        "1) Write only strategic steps (4-8 bullets). No calculations or detailed derivations. concise (each ≤18 words), strategy-only.\n"
        "2) You may include IF/THEN branches and checkpoints.\n"
        "3) Do NOT copy or paraphrase any <think> content; do NOT output the answer.\n"
        "4) Output only a single well-formed <plan>...</plan> block—no extra text."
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

def postprocess_plan(text: str) -> str:
    # vLLM 默认会移除 stop 字符串本身（即 </plan>），这里做稳健封装
    m = PLAN_REGEX.search(text)
    if m:
        inner = m.group(1).strip()
        return f"<plan>\n{inner}\n</plan>"
    # 若模型输出里缺少闭合标签或非标准结构，兜底包成完整块
    if "<plan>" in text:
        cut = text.split("</plan>")[0]
        inner = cut.split("<plan>", 1)[1].strip()
        return f"<plan>\n{inner}\n</plan>"
    return f"<plan>\n{text.strip()}\n</plan>"

def insert_plan_before_think(original_output: str, plan_block: str) -> str:
    # 保持“简单前置”策略，避免误命中奇怪的 <think> 变体
    return plan_block + "\n" + original_output

def batchify(it, n):
    buf=[]
    for x in it:
        buf.append(x)
        if len(buf)==n:
            yield buf; buf=[]
    if buf: yield buf

# ========= 加载数据集（math 子集） =========
print("Loading dataset split: math ...")
ds = load_dataset(
    "json",
    data_files={"math": [
        f"{BASE}/data/SFT/math/math_v1.1.jsonl",
        f"{BASE}/data/SFT/math/math_v1.jsonl",
    ]}
)["math"]

# 小样本试跑（大规模跑时删掉下一行）
ds = ds.select(range(128000))  # 10w条数据

# ========= tokenizer 仅用于 chat template =========
print(f"Using tokenizer from: {MODEL_NAME_OR_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH, trust_remote_code=True)
if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is None:
    # 大部分 Qwen 系列已内置 chat template；这里兜底不做强制
    pass

# ========= 初始化 vLLM（8×H200 张量并行） =========
print(f"Loading vLLM with TP={TP_SIZE} on model: {MODEL_NAME_OR_PATH}")
llm = LLM(
    model=MODEL_NAME_OR_PATH,
    tensor_parallel_size=TP_SIZE,     # 张量并行：8
    trust_remote_code=True,
    dtype="bfloat16",                 # H200 友好
)

sampling = SamplingParams(
    temperature=TEMPERATURE,
    top_p=TOP_P,
    seed=SEED,
    max_tokens=2048
)

# ========= 批量生成 plan =========
augmented_records = []
total = len(ds)
print(f"Total samples: {total}")

for step_idx, rows in enumerate(batchify(ds, BATCH_SIZE)):
    # 准备一批 chat prompts（vLLM 接收纯字符串）
    prompt_texts = []
    for ex in rows:
        problem  = extract_user_prompt(ex["input"])
        orig_out = ex["output"]
        msgs     = build_messages(problem, orig_out)
        prompt   = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=False
        )
        prompt_texts.append(prompt)

    # vLLM 批量推理
    results = llm.generate(prompt_texts, sampling_params=sampling)

    # 解析输出
    texts = [r.outputs[0].text for r in results]

    for ex, plan_text in zip(rows, texts):
        plan_block  = postprocess_plan(plan_text)
        new_output  = insert_plan_before_think(ex["output"], plan_block)
        rec         = dict(ex)
        rec["plan"] = plan_block
        rec["output_with_plan"] = new_output
        augmented_records.append(rec)

    if (step_idx + 1) % 50 == 0:
        print(f"Processed ~{(step_idx + 1) * BATCH_SIZE}/{total}")

# ========= 保存：HF dataset + LLaMA-Factory ShareGPT JSONL =========
# aug_ds = Dataset.from_list(augmented_records)
# aug_ds.save_to_disk(OUTPUT_DIR)
# print(f"[OK] HF Dataset saved to: {OUTPUT_DIR}")

with open(SFT_JSONL, "w", encoding="utf-8") as f:
    for i, ex in enumerate(augmented_records):
        convs=[]
        for m in ex["input"]:
            role = m.get("role","user")
            if role=="system":
                convs.append({"from":"system","value":m.get("content","")})
            elif role=="assistant":
                convs.append({"from":"assistant","value":m.get("content","")})
            else:
                convs.append({"from":"user","value":m.get("content","")})
        convs.append({"from":"assistant","value":ex["output_with_plan"]})
        item={"conversations":convs}
        f.write(json.dumps(item, ensure_ascii=False)+"\n")

print(f"[OK] ShareGPT JSONL saved to: {SFT_JSONL}")
print("Done.")
