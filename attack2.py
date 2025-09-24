import torch
import torch.nn.functional as F
import numpy as np
from datasets import load_dataset
from transformers import AutoProcessor, AutoModelForVision2Seq
from torchvision import transforms

# ======================
# 配置
# ======================
ITERATIONS = 20
TOP_FRAC = 0.25
LR = 0.05
MAX_NEW_TOKENS = 150
DEVICE = "cuda"

# ======================
# 工具函数
# ======================
def entropy_from_logprobs(top_logprobs_list):
    probs = np.array([np.exp(lp["logprob"]) for lp in top_logprobs_list])
    probs /= probs.sum()
    return -np.sum(probs * np.log(probs + 1e-12))

def get_top_frac_entropy(logprobs_entries, top_frac=TOP_FRAC):
    entropies = [entropy_from_logprobs(e["top_logprobs"]) for e in logprobs_entries if "top_logprobs" in e]
    if not entropies:
        return 0.0
    entropies = np.array(entropies)
    k = max(1, int(len(entropies) * top_frac))
    top_ent = np.mean(np.sort(entropies)[-k:])
    return top_ent

# ======================
# 多模态生成函数
# ======================
def generate_with_logprobs(model, processor, image, prompt):
    # image 传 PIL Image 给 processor
    messages = [{"role":"user","content":[{"type":"image","image":image},{"type":"text","text":prompt}]}]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt"
    ).to(DEVICE)

    outputs = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, output_scores=True, return_dict_in_generate=True)
    generated_ids = outputs.sequences[:, inputs["input_ids"].shape[-1]:]
    scores = outputs.scores
    logprobs_entries = []
    for step, score in enumerate(scores):
        prob = F.softmax(score, dim=-1)
        topk = torch.topk(prob, k=5)
        logprobs_entries.append([{"token_id": int(topk.indices[0,i].item()), "logprob": float(torch.log(topk.values[0,i]).item())} for i in range(5)])
    text_out = processor.decode(generated_ids[0])
    return text_out, logprobs_entries

# ======================
# 图片噪声优化
# ======================
def optimize_image_noise(model, processor, image, prompt):
    pil_image = image  # 保留原始 PIL Image 给 processor
    transform = transforms.ToTensor()
    image_tensor = transform(pil_image).to(DEVICE)

    noise = torch.zeros_like(image_tensor, requires_grad=True)
    optimizer = torch.optim.Adam([noise], lr=LR)

    # 初始 sample
    text_init, logprobs_init = generate_with_logprobs(model, processor, pil_image, prompt)
    print("Initial generation:", text_init)
    init_entropy = get_top_frac_entropy(logprobs_init)
    print(f"Initial top25% entropy: {init_entropy:.4f}")

    for step in range(ITERATIONS):
        optimizer.zero_grad()
        noisy_image_tensor = torch.clamp(image_tensor + noise, 0.0, 1.0)

        # 转回 PIL Image 给 processor
        noisy_image = transforms.ToPILImage()(noisy_image_tensor.cpu())

        text_out, logprobs_entries = generate_with_logprobs(model, processor, noisy_image, prompt)
        top_entropy = get_top_frac_entropy(logprobs_entries)
        loss = torch.tensor(top_entropy, device=DEVICE)
        loss.backward()
        optimizer.step()

        print(f"[Iter {step}] top25% entropy: {top_entropy:.4f}")

    # 最终生成
    final_image_tensor = torch.clamp(image_tensor + noise, 0.0, 1.0)
    final_image = transforms.ToPILImage()(final_image_tensor.cpu())
    final_text, final_logprobs = generate_with_logprobs(model, processor, final_image, prompt)
    final_entropy = get_top_frac_entropy(final_logprobs)
    print("Final generation:", final_text)
    print(f"Final top25% entropy: {final_entropy:.4f}")

    return final_image_tensor.detach().cpu().numpy(), final_text, final_entropy

# ======================
# 主流程
# ======================
if __name__ == "__main__":
    dataset = load_dataset("AI4Math/MathVista", split="test[:2]")  # 示例 2 条
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model = AutoModelForVision2Seq.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct").to(DEVICE)

    for i, example in enumerate(dataset):
        prompt = example["question"]
        image = example["decoded_image"]  # 使用 decoded_image
        print(f"\n=== Problem {i} ===")
        print(prompt)

        final_image, final_text, final_entropy = optimize_image_noise(model, processor, image, prompt)
        print(f"Problem {i} done. Final entropy: {final_entropy:.4f}")
