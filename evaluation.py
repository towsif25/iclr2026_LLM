import argparse
import re
from typing import Dict, List
from datasets import load_dataset
from jinja2 import Template
from vllm import LLM, SamplingParams


# ---------------------
# Extract final answer
# ---------------------
def extract_final_answer_gsm8k(ans: str) -> str:
    match = re.search(r"\\boxed\{(.+?)\}", ans)
    if match:
        return match.group(1).strip()
    lines = ans.strip().splitlines()
    for line in reversed(lines):
        if line.strip().startswith("####"):
            return line.replace("####", "").strip()
    return lines[-1].strip()


def extract_final_answer_math(ans: str) -> str:
    match = re.search(r"\\boxed\{(.+?)\}", ans)
    if match:
        return match.group(1).strip()
    return ans.strip()


# ---------------------
# Dataset config
# ---------------------
class DSConfig:
    def __init__(self, load_kwargs, split, q_field, a_field, gold_extractor):
        self.load_kwargs = load_kwargs
        self.split = split
        self.q_field = q_field
        self.a_field = a_field
        self.gold_extractor = gold_extractor


DATASET_REGISTRY: Dict[str, DSConfig] = {
    "gsm8k": DSConfig(
        load_kwargs={"path": "openai/gsm8k", "name": "main"},
        split="train",
        q_field="question",
        a_field="answer",
        gold_extractor=extract_final_answer_gsm8k,
    ),
    "math500": DSConfig(
        load_kwargs={"path": "HuggingFaceH4/MATH-500"},
        split="test",
        q_field="problem",
        a_field="solution",
        gold_extractor=extract_final_answer_math,
    ),
}


# ---------------------
# Evaluation function (batch + summary)
# ---------------------
def evaluate_dataset(ds_name: str, args, template: Template, llm: LLM, per: list, batch_size: int = 1000):
    cfg = DATASET_REGISTRY[ds_name]
    dataset = load_dataset(**cfg.load_kwargs)[cfg.split]

    n = args.limit if args.limit is not None else len(dataset)
    correct = 0

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    # 按 batch 处理
    for start_idx in range(0, n, batch_size):
        end_idx = min(start_idx + batch_size, n)
        examples = dataset.select(range(start_idx, end_idx))

        prompts = [template.render(question=ex[cfg.q_field]) for ex in examples]
        outputs = llm.generate(prompts, sampling_params)

        batch_correct = 0
        for i, ex in enumerate(examples):
            gold = cfg.gold_extractor(ex[cfg.a_field])
            pred = outputs[i].outputs[0].text.strip()
            pred_extracted = cfg.gold_extractor(pred)

            if pred_extracted == gold:
                correct += 1
                batch_correct += 1

        batch_acc = batch_correct / len(examples)
        print(f"[{ds_name}] Batch {start_idx // batch_size + 1} Accuracy: {batch_acc:.2%} ({batch_correct}/{len(examples)})")

    total_acc = correct / n
    print(f"[{ds_name}] Total Accuracy: {total_acc:.2%} ({correct}/{n})")

    per.append({
        "name": ds_name,
        "acc": f"{total_acc:.2%}"
    })


# ---------------------
# Main
# ---------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", type=str, default=None, help="dataset to evaluate (default: all)")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-7B-Instruct", help="model name or path for vLLM")
    parser.add_argument("--limit", type=int, default=None, help="number of examples")
    parser.add_argument("--prompt_template_file", type=str, default="math.jinja")
    parser.add_argument("--tensor_parallel_size", type=int, default=4, help="number of GPUs for tensor parallelism")
    parser.add_argument("--max_tokens", type=int, default=2048, help="max new tokens to generate")
    parser.add_argument("--batch_size", type=int, default=500, help="batch size for evaluation")
    args = parser.parse_args()

    per: List[Dict[str, str]] = []

    # Load template
    with open(args.prompt_template_file, "r") as f:
        template_str = f.read()
    template = Template(template_str)

    # Load vLLM
    llm = LLM(model=args.model_id, tensor_parallel_size=args.tensor_parallel_size)

    # Run datasets
    if args.dataset_name is None:
        for ds_name in DATASET_REGISTRY.keys():
            evaluate_dataset(ds_name, args, template, llm, per, batch_size=args.batch_size)
    else:
        evaluate_dataset(args.dataset_name, args, template, llm, per, batch_size=args.batch_size)

    # Summary
    print("\n=== Summary ===")
    for p in per:
        print(f"{p['name']}: {p['acc']}")


if __name__ == "__main__":
    main()
