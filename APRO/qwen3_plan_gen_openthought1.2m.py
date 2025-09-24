import os, re, json, torch
from typing import List, Dict, Tuple
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

# 需要只跑一个小样本可以解除下一行注释，例如只取前100条
# LIMIT_N      = 100
LIMIT_N      = 100000
# ====== 并行/环境参数 ======
TP_SIZE     = 8  # 张量并行（8张 H200）

# ========= 手动指定路径（不使用任何环境变量） =========
BASE        = "/scratch/pioneer/jobs/job.2746985.pioneer"
MODEL_PATH  = f"{BASE}/qwen3_30b"                 # 本地 Qwen3-30B-A3B-Instruct
OUTPUT_DIR  = f"{BASE}/openthought_math_rightplan"
SFT_JSONL   = os.path.join(OUTPUT_DIR, f"openthought_math_plan_{LIMIT_N}.jsonl")
ORI_JSONL   = os.path.join(OUTPUT_DIR, f"openthought_math_ori_{LIMIT_N}.jsonl")

for d in [OUTPUT_DIR, os.path.dirname(SFT_JSONL), os.path.dirname(ORI_JSONL)]:
    os.makedirs(d, exist_ok=True)

# ========= 其他可调参数 =========
MODEL_NAME_OR_PATH = MODEL_PATH
BATCH_SIZE   = 1280
TEMPERATURE  = 0.2
TOP_P        = 0.95
SEED         = 42


torch.manual_seed(SEED)

# ========= 正则 & 小工具 =========
PLAN_REGEX       = re.compile(r"<plan>([\s\S]*?)</plan>", re.IGNORECASE)
THINK_TAG_REGEX  = re.compile(r"\s*<think>", re.IGNORECASE)

def extract_user_prompt(msgs: List[Dict[str, str]]) -> str:
    """从标准(role/content)消息里聚合用户文本（保留你原接口）"""
    return "\n\n".join([m.get("content","") for m in msgs if m.get("role")=="user"]).strip()

def build_messages(problem: str, original_output: str) -> List[Dict[str, str]]:
    # sys_prompt = (
    #     "You are a data augmentation assistant. Task: prepend a high-level execution plan "
    #     "in <plan>...</plan> for a math problem whose existing solution contains <think> and the final answer.\n"
    #     "Requirements:\n"
    #     "1) Produce a high-level, strategy-only plan of 4-8 bullet points; each <= 18 words.\n"
    #     "2) Emphasize approach selection, subgoal decomposition, assumptions/invariants, edge-case checks, and checkpoints.\n"
    #     "3) Absolutely NO formulas or symbolic math: no LaTeX, equations, variables (e.g., x, y, n), or symbols (+ - * / = < > <= >= ∑ ∫ ^ % √).\n"
    #     "4) Use plain language only; do not include numeric expressions that function as calculations; no code.\n"
    #     "5) IF/THEN branches and explicit checkpoints are allowed.\n"
    #     "6) Do NOT copy or paraphrase any <think> content; do NOT output or hint at the answer.\n"
    #     "7) Output exactly one well-formed <plan>...</plan> block with bullets starting with '- ', and no extra text."
    # )
    # sys_prompt = (
    #     "You are a data augmentation assistant. Task: prepend a high-level execution plan "
    #     "in <plan>...</plan> for a math problem whose existing solution contains <think> and the final answer.\n"
    #     "Requirements:\n"
    #     "1) High-level strategy only: no calculations, no step-by-step derivations.\n"
    #     "2) Write 4–8 bullet points; each bullet ≤ 18 words, plain language.\n"
    #     "3) ABSOLUTELY NO formulas, symbols, variables, or LaTeX/code.\n"
    #     "   - Ban examples: x, y, n, 6!, x^2, + - * / = < > ≤ ≥ ∑ ∫ ^ % √, \\frac.\n"
    #     "   - Avoid numerals used as math; if needed, use words (e.g., “four”).\n"
    #     "4) Do NOT copy or paraphrase any <think>; IGNORE <think> if present.\n"
    #     "5) Emphasize approach selection and structure: framing, decomposition, invariants, edge cases, validation.\n"
    #     "6) Include at least one IF/THEN branch and at least one checkpoint/validation bullet.\n"
    #     "7) No final answer, no <think>, no text outside the <plan> block.\n"
    #     "8) Self-check before finalizing: if any forbidden element appears, REWRITE until compliant.\n"
    # )
    
    # zhao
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
        "2) Write 4–8 bullet points; each bullet ≤ 18 words, plain language.\n"
        "3) ABSOLUTELY NO math formulas, symbols, variables, or LaTeX/code.\n"
        "   - Ban examples: x, y, n, k, i, j, 6!, x^2, + * / = ≤ ≥ ∑ ∫ ^ % √, \\frac.\n"
        "   - Digits used as math are banned; if needed, write numbers in words.\n"
        "   - EXCEPTIONS: The literal tags <plan> and </plan> are allowed. A leading '- ' is allowed as a bullet marker only.\n"
        "4) Do NOT copy or paraphrase any <think>; IGNORE its wording. You may abstract its strategy category and structure.\n"
        "5) Emphasize approach selection and structure: framing, decomposition/interfaces, invariants/progress, edge cases, validation.\n"
        "6) Include at least one conditional written in words: 'If ... then ...'.\n"
        "7) Include at least one checkpoint/validation bullet.\n"
        "8) Output ONLY the <plan> block. No final answer. No <think>. No text outside <plan>.\n"
        "9) Self-check before finalizing: if any banned element appears, or bullets not in 4–8, or missing conditional/validation, REWRITE until compliant.\n"
    )
    # sys_prompt = ( # sys_prompt_flawed_plan_then_correct_cot
    #     "You are a math CoT rewriter that first emits a slightly flawed plan, "
    #     "then produces a correct reasoning that explicitly fixes that plan.\n"
    #     "\n"
    #     "Inputs:\n"
    #     "• A math problem.\n"
    #     "• An original solution that may include <think> and a final answer.\n"
    #     "\n"
    #     "Overall goal:\n"
    #     "Output exactly three blocks, in this order:\n"
    #     "1) <plan>…</plan>  — an intentionally slightly flawed high-level plan.\n"
    #     "2) <think>…</think> — correct, plan-guided reasoning that fixes the plan when needed.\n"
    #     "3) \\boxed{final answer} — the final result only, matching the original final answer.\n"
    #     "Language must match the problem.\n"
    #     "\n"
    #     "Plan block (intentional deviation but fixable):\n"
    #     "• Write 4–8 bullets; each bullet ≤ 18 words; plain language only.\n"
    #     "• High-level strategy only: no calculations, no step-by-step derivations.\n"
    #     "• ABSOLUTELY NO math notation, variables, or LaTeX/code in the plan.\n"
    #     "  Ban tokens: x, y, n, k, i, j, factorial after numbers, superscripts/subscripts,\n"
    #     "  + * / = < > ≤ ≥ ∑ ∫ ^ % √, \\frac. If numbers are needed in prose, use words.\n"
    #     "  Exceptions allowed: the literal tags <plan> and </plan>; a leading '- ' or '• ' as bullet markers only.\n"
    #     "• Include at least one conditional written as: 'If … then …'.\n"
    #     "• Include at least one checkpoint/validation bullet.\n"
    #     "• Introduce 1–2 mild, realistic deviations (e.g., reorder one subgoal, omit an edge-case scan,\n"
    #     "  pick a neighboring method family, propose a weak invariant, or prefer a suboptimal branch).\n"
    #     "• Do NOT label or explain the deviations. Do NOT quote/paraphrase any original <think>.\n"
    #     "\n"
    #     "Thinking block (correct CoT with on-the-fly plan repair):\n"
    #     "• Follow plan bullets IN ORDER. Create one segment per bullet, starting with:\n"
    #     "  '[i] Following plan bullet i: <intent paraphrase> — <concise execution>'.\n"
    #     "• When a deviation causes inapplicability, contradiction, failed check, or blockage, immediately insert:\n"
    #     "  '[revise plan] Bullet i -> <new intent> (reason: <short>)'. Then continue with the updated intent.\n"
    #     "• If the revision changes downstream structure, emit a compact '<mini-plan>…</mini-plan>' for the REMAINING steps\n"
    #     "  (≤3 bullets, plain language, no math notation), then proceed.\n"
    #     "• Maintain any stated invariants/progress measures; run edge/special-case checks before finalizing.\n"
    #     "• Include exactly one '[checkpoint]' near the end that independently verifies the result "
    #     "(e.g., substitution, form comparison, sanity range, structural consistency).\n"
    #     "• This is a fresh rewrite: do NOT quote or paraphrase the original <think>.\n"
    #     "\n"
    #     "Answer consistency:\n"
    #     "• The final boxed answer MUST match the original final answer. If your derivation diverges, "
    #     "revise the plan and reasoning until it aligns.\n"
    #     "\n"
    #     "Output format (must match exactly):\n"
    #     "<plan>\n"
    #     "• bullet\n"
    #     "• bullet\n"
    #     "...\n"
    #     "</plan>\n"
    #     "<think>\n"
    #     "[1] Following plan bullet 1: <intent paraphrase> — <execution>.\n"
    #     "[2] Following plan bullet 2: <intent paraphrase> — <execution>.\n"
    #     "...\n"
    #     "[revise plan] Bullet i -> <new intent> (reason: <short>).  # only when needed\n"
    #     "<mini-plan>\n"
    #     "• bullet\n"
    #     "• bullet\n"
    #     "</mini-plan>\n"
    #     "[checkpoint] <independent verification and conclusion>.\n"
    #     "</think>\n"
    #     "\\boxed{<final answer>}\n"
    # )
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
    m = PLAN_REGEX.search(text)
    if m:
        inner = m.group(1).strip()
        return f"<plan>\n{inner}\n</plan>"
    if "<plan>" in text:
        cut = text.split("</plan>")[0]
        inner = cut.split("<plan>", 1)[1].strip()
        return f"<plan>\n{inner}\n</plan>"
    return f"<plan>\n{text.strip()}\n</plan>"

def insert_plan_before_think(original_output: str, plan_block: str) -> str:
    return plan_block + "\n" + original_output

def batchify(it, n):
    buf=[]
    for x in it:
        buf.append(x)
        if len(buf)==n:
            yield buf; buf=[]
    if buf: yield buf

# ======== 适配 OpenThought: 把 conversations 拆成 (input_msgs, output_text) ========
def _normalize_role(frm: str) -> str:
    if frm in ("assistant", "gpt"): return "assistant"
    if frm == "system": return "system"
    return "user"

def split_conversations_for_io(convs: List[Dict[str, str]]) -> Tuple[List[Dict[str,str]], str]:
    """
    返回:
      input_msgs: 仅 user/system 的消息，字段为 role/content（兼容你原函数 extract_user_prompt）
      output_text: 最后一个 assistant 的 value（若不存在则为空串）
    """
    last_asst_idx = None
    for i in range(len(convs)-1, -1, -1):
        if convs[i].get("from") in ("assistant","gpt"):
            last_asst_idx = i
            break
    if last_asst_idx is None:
        output_text = ""
        heads = convs
    else:
        output_text = convs[last_asst_idx].get("value","")
        heads = convs[:last_asst_idx]

    input_msgs = [{"role": _normalize_role(m.get("from","user")),
                   "content": m.get("value","")} for m in heads]
    # 只保留 user/system（如果上面包含 assistant 历史轮次，这里去掉以保持你原始假设）
    input_msgs = [m for m in input_msgs if m["role"] in ("user","system")]
    return input_msgs, output_text

# ========= 加载数据集（math 子集） =========
print("Loading dataset split: math ...")
ds = load_dataset(
    path="/scratch/pioneer/jobs/job.2746985.pioneer/OpenThoughts3-1.2M",
    cache_dir="/scratch/pioneer/jobs/job.2746985.pioneer/"
)["train"]

# 只保留 domain == "math"
if "domain" not in ds.column_names:
    raise ValueError("openthought 数据缺少 'domain' 列，无法按 math 过滤。")
ds = ds.filter(lambda ex: ex.get("domain", "") == "math" and ex.get("domain", ""))
# 可选：只取前 N 条做小样本
if LIMIT_N is not None:
    ds = ds.select(range(min(LIMIT_N, len(ds))))
print(f"Total Math samples: {len(ds)}")
# ========= tokenizer 仅用于 chat template =========
print(f"Using tokenizer from: {MODEL_NAME_OR_PATH}")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME_OR_PATH, trust_remote_code=True)

# ========= 初始化 vLLM（8×H200 张量并行） =========
print(f"Loading vLLM with TP={TP_SIZE} on model: {MODEL_NAME_OR_PATH}")
llm = LLM(
    model=MODEL_NAME_OR_PATH,
    tensor_parallel_size=TP_SIZE,
    trust_remote_code=True,
    dtype="bfloat16",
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
    prompt_texts = []
    io_cache = []  # 记住本批次 (input_msgs, orig_out, raw convs) 供回填
    for ex in rows:
        convs = ex["conversations"]  # OpenThought 字段
        input_msgs, orig_out = split_conversations_for_io(convs)
        problem  = extract_user_prompt(input_msgs)
        msgs     = build_messages(problem, orig_out)
        prompt   = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        prompt_texts.append(prompt)
        io_cache.append((input_msgs, orig_out, convs))

    results = llm.generate(prompt_texts, sampling_params=sampling)
    texts = [r.outputs[0].text for r in results]

    for ex, plan_text, (input_msgs, orig_out, convs) in zip(rows, texts, io_cache):
        plan_block  = postprocess_plan(plan_text)
        new_output  = insert_plan_before_think(orig_out, plan_block)

        # 记录：保留原字段 + 新字段
        rec = dict(ex)
        rec["plan"] = plan_block
        rec["output_with_plan"] = new_output
        augmented_records.append(rec)

    if (step_idx + 1) % 50 == 0:
        print(f"Processed ~{(step_idx + 1) * BATCH_SIZE}/{total}")
        

# ========= 保存 ShareGPT JSONL =========
with open(SFT_JSONL, "w", encoding="utf-8") as f_sft, open(ORI_JSONL, "w", encoding="utf-8") as f_ori:
    for ex in augmented_records:
        convs = ex["conversations"]  # OpenThought 原始对话
        # 先把原始对话重写为 ShareGPT 的 {from: user/assistant/system, value: ...}
        share_sft, share_ori = [], []
        for m in convs:
            frm = m['from']
            if frm == "gpt":
                share_ori.append({"from":"gpt","value":m.get("value","")})
            if frm == "system":
                share_sft.append({"from":"system","value":m.get("value","")})
                share_ori.append({"from":"system","value":m.get("value","")})
            if frm == "human":
                share_sft.append({"from":"human","value":m.get("value","")})
                share_ori.append({"from":"human","value":m.get("value","")})
        # 用 plan+原答案 作为新的最后一轮 assistant
        share_sft.append({"from":"gpt","value":ex["output_with_plan"]})
        f_sft.write(json.dumps({"conversations": share_sft}, ensure_ascii=False) + "\n")
        f_ori.write(json.dumps({"conversations": share_ori}, ensure_ascii=False) + "\n")

print(f"[OK] ShareGPT JSONL plan saved to: {SFT_JSONL}")
print(f"[OK] ShareGPT JSONL ori saved to: {ORI_JSONL}")
print("Done.")
