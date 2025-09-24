# export_math_to_sharegpt.py
import os, json
from typing import List, Dict
from datasets import load_dataset, Dataset

# ========= 手动指定路径 =========
BASE        = "/scratch/pioneer/jobs/job.2746985.pioneer"
OUTPUT_DIR  = f"{BASE}/math"
SFT_JSONL   = os.path.join(OUTPUT_DIR, "sharegpt_out.jsonl")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========= 可调：是否截断前 N 条做快速导出（None 表示全量） =========
LIMIT = 5000  # 例如想先抽样 100_000 就设为 100_000

def _norm_messages(msgs: List[Dict]) -> List[Dict]:
    """
    将输入的对话列表统一成 ShareGPT 的 {'from': 'human'|'gpt'|'system', 'value': '...'} 形式
    支持两种源格式：
      1) {'role': 'user'|'assistant'|'system', 'content': '...'}
      2) {'from': 'human'|'gpt'|'system', 'value': '...'}
    """
    out = []
    for m in msgs:
        if "role" in m:  # 典型 messages 格式
            role = m.get("role")
            text = m.get("content", "")
            if role == "user":
                frm = "human"
            elif role == "assistant":
                frm = "gpt"
            elif role == "system":
                frm = "system"
            else:
                # 其他未知角色一律按 human 处理，避免报错
                frm = "human"
            out.append({"from": frm, "value": text})
        elif "from" in m and "value" in m:
            # 已经是 ShareGPT 风格，直接通过（但规范一下 human/gpt 命名）
            frm = m["from"]
            if frm in ("user", "human"):
                frm = "human"
            elif frm in ("assistant", "gpt"):
                frm = "gpt"
            out.append({"from": frm, "value": m["value"]})
        # 其他情况忽略该条
    return out

def main():
    print("Loading dataset split: math ...")
    ds = load_dataset(
        "json",
        data_files={"math": [
            f"{BASE}/Llama-Nemotron-Post-Training-Dataset/SFT/math/math_v1.1.jsonl",
            f"{BASE}/Llama-Nemotron-Post-Training-Dataset/SFT/math/math_v1.jsonl",
        ]}
    )["math"]

    if LIMIT is not None:
        ds = ds.select(range(min(LIMIT, len(ds))))
    total = len(ds)
    print(f"Total samples to export: {total}")

    # —— 直接导出为 ShareGPT JSONL —— #
    written = 0
    with open(SFT_JSONL, "w", encoding="utf-8") as f:
        for ex in ds:
            # 1) 取题面/上下文：在 ex['input']（列表）
            msgs = ex.get("input", [])
            if not isinstance(msgs, list):
                # 某些数据可能是字符串；兜底包装成单轮 user
                msgs = [{"role": "user", "content": str(msgs)}]
            convs = _norm_messages(msgs)

            # 2) 追加最终回答：ex['output']（字符串）
            out_text = ex.get("output", "")
            convs.append({"from": "gpt", "value": out_text})

            item = {"conversations": convs}
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            written += 1
            if written % 10000 == 0:
                print(f"written: {written}/{total}")

    print(f"[OK] ShareGPT JSONL saved to: {SFT_JSONL}")

    # （可选）同时保存一个 HF Dataset 目录，后续便于快速复用/检视
    try:
        hf_ds = Dataset.from_list([{"conversations": []}])  # 占位，避免占用太久内存
        # 不真正构造全量样本到内存，这里只给个提示；如需 HF 格式可另写流式构造
        print("[Info] 如需保存为 HF Dataset，可用 datasets 的 jsonl -> load_dataset('json') 再 push_to_hub。")
    except Exception as e:
        print(f"[Warn] HF Dataset save skipped: {e}")

if __name__ == "__main__":
    main()
