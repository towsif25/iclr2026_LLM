import time
from vllm import LLM, SamplingParams
from tqdm import tqdm

def benchmark_model(model_name: str, prompts: list[str], num_runs: int = 5):
    llm = LLM(model=model_name, tensor_parallel_size=4)  # 多卡改成 GPU 数量
    sampling_params = SamplingParams(temperature=0.0)

    # 预热
    _ = llm.generate(prompts, sampling_params)

    times = []
    token_counts = []
    print(f"\n开始测试 [{model_name}] ...")
    for i in tqdm(range(num_runs), desc=f"Running {model_name}", unit="run"):
        start = time.time()
        outputs = llm.generate(prompts, sampling_params)
        end = time.time()
        elapsed = end - start
        times.append(elapsed)

        # 统计 tokens
        total_tokens = sum(
            sum(len(o.token_ids) for o in out.outputs) for out in outputs
        )
        token_counts.append(total_tokens)

        # 打印输出（只显示前 100 字符）
        first_output = outputs[0].outputs[0].text.strip()
        tqdm.write(f"Run {i+1}, Time: {elapsed:.3f}s, Tokens: {total_tokens}, "
                   f"First output: {first_output}...")

    avg_time = sum(times) / len(times)
    avg_tokens = sum(token_counts) / len(token_counts)
    throughput = avg_tokens / avg_time

    print(f"\n[{model_name}] 平均推理时间: {avg_time:.3f} 秒 "
          f"| 平均 tokens: {avg_tokens:.1f} "
          f"| 吞吐量: {throughput:.1f} tokens/s")

    return avg_time, throughput

if __name__ == "__main__":
    model_1 = "/scratch/pioneer/jobs/job.2746985.pioneer/qwen-7b"
    model_2 = "/scratch/pioneer/jobs/job.2746985.pioneer/qwen2.5_7b_math_sft_full_1_10k_rightplan/checkpoints/qwen2.5_7b_math_sft_full_1_10k_rightplan"

    test_prompts = [
        "Explain the theory of relativity in simple terms.",
        "Write a Python function to calculate Fibonacci numbers.",
    ]

    print("===== 测试模型 1 =====")
    # t1, th1 = benchmark_model(model_1, test_prompts)

    print("===== 测试模型 2 =====")
    t2, th2 = benchmark_model(model_2, test_prompts)

    print(f"\n对比结果:\n"
          f"{model_1}: {t1:.3f}s 平均 | {th1:.1f} tokens/s\n"
          f"{model_2}: {t2:.3f}s 平均 | {th2:.1f} tokens/s")
