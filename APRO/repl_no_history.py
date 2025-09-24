#!/usr/bin/env python3
# repl_no_history.py
# 交互式 vLLM 对话（无 history，每轮独立）

import argparse
from vllm import LLM, SamplingParams

def build_prompt(tokenizer, user_text: str, system_prompt: str | None):
    """
    如果模型含 chat template，则用 chat 模板构造单轮消息；
    否则直接返回用户文本（加可选的系统前缀）。
    """
    has_chat_template = getattr(tokenizer, "chat_template", None) not in (None, "")
    if has_chat_template and hasattr(tokenizer, "apply_chat_template"):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_text})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    # 无模板：简单拼接（不保留任何历史）
    if system_prompt:
        return f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_text}"
    return user_text

def main():
    parser = argparse.ArgumentParser(description="Interactive vLLM REPL without history.")
    parser.add_argument("--model", default="/scratch/pioneer/jobs/job.2746985.pioneer/qwen2.5_7b_math_sft_full_3_10k_plan_fom_train/checkpoints/qwen2.5_7b_math_sft_full_3_10k_plan_fom_train/checkpoint-600", help="HF hub 名称或本地路径，如 Qwen/Qwen2-7B-Instruct")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_tokens", type=int, default=25000)
    parser.add_argument("--dtype", default="bfloat16", help="auto / float16 / bfloat16 / float32")
    parser.add_argument("--tp", type=int, default=4, help="tensor_parallel_size")
    parser.add_argument("--system", type=str, default="Your role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into three main sections: Planning, Thought and Solution. In the Planning section, a high-level execution plan is provided for the problem. It consists of plain-language bullet points that describe the overall strategy, decomposition steps, conditional reasoning, and validation checks. No formulas, variables, or calculations are included, using the specified format: <plan> {plan with steps separated with '\n\n'} </plan> Only one <plan> block should appear, and it must come before any other section. In the Thought section, detail your reasoning process using the specified format: <think> {thought with steps separated with '\n\n'} </think> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps, avoid excessive repetition or speculative loops; stop when the reasoning is sufficient to support a reliable conclusion. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: {final formatted, precise, and clear solution} Now, try to solve the following question through the above guidelines:", help="可选：系统提示词（不影响无历史的性质）")
    # parser.add_argument("--system", type=str, default="You are Qwen, created by Alibaba Cloud. You are a helpful assistant.")
    # parser.add_argument("--system", type=str, default="Your role as an assistant involves thoroughly exploring questions through a systematic long thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracing, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution. In the Thought section, detail your reasoning process using the specified format: <|begin_of_thought|> {thought with steps separated with '\n\n'} <|end_of_thought|> Each step should include detailed considerations such as analisying questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The solution should remain a logical, accurate, concise expression style and detail necessary step needed to reach the conclusion, formatted as follows: <|begin_of_solution|> {final formatted, precise, and clear solution} <|end_of_solution|> Now, try to solve the following question through the above guidelines:")
    args = parser.parse_args()

    print(f"Loading model: {args.model} ...")
    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        tensor_parallel_size=args.tp,
    )
    tokenizer = llm.get_tokenizer()

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    print("\n=== vLLM REPL (no history) ===")
    print("输入你的问题，或键入 'exit' / 'quit' 退出。\n")

    try:
        while True:
            try:
                user_text = input("You > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye.")
                break

            if user_text.lower() in {"exit", "quit"}:
                print("Bye.")
                break
            if not user_text:
                continue

            # 构造“单轮”提示词（不附加过往内容）
            prompt = build_prompt(tokenizer, user_text, args.system if args.system else None)

            # 单轮生成：每次只传一个全新的 prompt
            outputs = llm.generate([prompt], sampling)
            text = outputs[0].outputs[0].text.strip()

            print("\nModel > " + text + "\n")

    except Exception as e:
        print(f"[Error] {e}")

if __name__ == "__main__":
    main()
