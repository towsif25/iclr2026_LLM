# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """
# sample_drop_and_push_hf.py

# 功能：
#  - 从 Hugging Face 加载数据集（例如: zwhe99/DeepMath-103K）
#  - 随机抽取 N 条（默认 13000，默认使用随机 seed，每次不同）
#  - 删除字段 r1_solution_1, r1_solution_2, r1_solution_3（若存在）
#  - 保存为 JSONL
#  - 可选：创建并 push 到 Hugging Face dataset repo

# 依赖：
#  pip install datasets huggingface_hub
# 环境变量（上传时需要）：
#  export HF_TOKEN="hf_xxx"
# """

# import os
# import argparse
# import json
# import random
# from datasets import load_dataset, Dataset
# from huggingface_hub import HfApi

# DEFAULT_DROP = ["r1_solution_1", "r1_solution_2", "r1_solution_3"]

# def load_target_dataset(hf_id, split=None):
#     ds = load_dataset(hf_id, split=split) if split else load_dataset(hf_id)
#     if isinstance(ds, dict):
#         first = list(ds.keys())[0]
#         ds = ds[first]
#     return ds

# def sample_dataset(ds, n=13000, seed=None):
#     total = len(ds)
#     if n > total:
#         print(f"[WARN] 请求 {n} 条，但数据集中只有 {total} 条。将返回全部。")
#         n = total
#     # 如果 seed 为 None，则生成一个随机 seed（便于可追溯）
#     if seed is None:
#         seed = random.SystemRandom().randint(0, 2**31-1)
#         print(f"[INFO] 未提供 seed，使用随机 seed = {seed}")
#     else:
#         print(f"[INFO] 使用指定 seed = {seed}")
#     sampled = ds.shuffle(seed=seed).select(range(n))
#     return sampled, seed

# def drop_fields_from_dataset(ds, drop_fields):
#     present = [f for f in drop_fields if f in ds.column_names]
#     if not present:
#         print("[INFO] 待删除字段在 dataset 中不存在，无需删除。")
#         return ds
#     print("[INFO] 将移除字段：", present)
#     try:
#         ds2 = ds.remove_columns(present)
#         return ds2
#     except Exception as e:
#         print("[WARN] remove_columns 失败，尝试逐条删除，错误：", e)
#     # fallback：逐样本 pop
#     def _pop(example, fields=present):
#         for k in fields:
#             example.pop(k, None)
#         return example
#     ds2 = ds.map(_pop, batched=False)
#     return ds2

# def save_jsonl(ds, out_path):
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     with open(out_path, "w", encoding="utf-8") as f:
#         for ex in ds:
#             f.write(json.dumps(ex, ensure_ascii=False) + "\n")
#     print("[INFO] 已保存 JSONL ->", out_path)

# def create_hf_dataset_repo(hf_repo_name, token, private=False):
#     api = HfApi()
#     try:
#         api.create_repo(repo_id=hf_repo_name, token=token, repo_type="dataset", private=private)
#         print("[INFO] HF dataset repo 创建成功：", hf_repo_name)
#     except Exception as e:
#         print("[INFO] create_repo 可能失败或已存在（忽略）：", e)

# def push_dataset_to_hf(ds: Dataset, hf_repo_name: str, token: str, private=False):
#     try:
#         ds.push_to_hub(hf_repo_name, token=token, private=private)
#         print("[INFO] 已 push dataset 到 Hugging Face Hub:", hf_repo_name)
#     except Exception as e:
#         print("[ERROR] push_to_hub 失败：", e)
#         raise

# def upload_additional_files(out_dir, out_filename, hf_repo_name, token):
#     api = HfApi()
#     try:
#         api.upload_file(path_or_fileobj=os.path.join(out_dir, "README.md"),
#                         path_in_repo="README.md",
#                         repo_id=hf_repo_name,
#                         repo_type="dataset",
#                         token=token)
#         api.upload_file(path_or_fileobj=os.path.join(out_dir, out_filename),
#                         path_in_repo=out_filename,
#                         repo_id=hf_repo_name,
#                         repo_type="dataset",
#                         token=token)
#         print("[INFO] 已将 README 和 JSONL 上传到 dataset repo 根目录。")
#     except Exception as e:
#         print("[WARN] 上传 README/JSONL 到 repo 时出错：", e)

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument("--hf_id", required=True, help="HuggingFace 数据集 id，例如 zwhe99/DeepMath-103K")
#     parser.add_argument("--split", default=None, help="可选：split 名称（如 train/test）")
#     parser.add_argument("--n", type=int, default=13000, help="抽样条目数（默认 13000）")
#     parser.add_argument("--seed", type=int, default=None, help="可选：指定 seed（默认随机）")
#     parser.add_argument("--out_dir", default="./deepmath_13k", help="输出目录")
#     parser.add_argument("--out_filename", default="deepmath_13k.jsonl", help="输出 JSONL 文件名")
#     parser.add_argument("--drop_fields", nargs="+", default=DEFAULT_DROP, help="要删除的字段（默认删除 r1_solution_*）")
#     parser.add_argument("--upload_hf", action="store_true", help="是否上传到 Hugging Face Hub（dataset repo）")
#     parser.add_argument("--hf_repo_name", help="上传到 HF 的 repo 名（username/repo_name）")
#     parser.add_argument("--hf_private", action="store_true", help="是否创建为私有 dataset repo（需要付费权限）")
#     args = parser.parse_args()

#     print("[STEP] 加载数据集:", args.hf_id, " split=", args.split)
#     ds = load_target_dataset(args.hf_id, split=args.split)
#     print("[INFO] 原始数据条数：", len(ds))

#     sampled, used_seed = sample_dataset(ds, n=args.n, seed=args.seed)
#     print("[INFO] 抽样后条数：", len(sampled))

#     processed = drop_fields_from_dataset(sampled, args.drop_fields)

#     out_path = os.path.join(args.out_dir, args.out_filename)
#     save_jsonl(processed, out_path)

#     readme_text = f"# Sampled subset of {args.hf_id}\n\nThis repo contains {len(processed)} items sampled from {args.hf_id} (seed={used_seed}).\n\nDropped fields: {args.drop_fields}\n\nLicense: please check original dataset license on Hugging Face.\n"
#     os.makedirs(args.out_dir, exist_ok=True)
#     with open(os.path.join(args.out_dir, "README.md"), "w", encoding="utf-8") as f:
#         f.write(readme_text)
#     print("[INFO] 已写 README 到", args.out_dir)

#     if args.upload_hf:
#         hf_token = os.environ.get("HF_TOKEN")
#         if not hf_token:
#             raise SystemExit("[ERROR] 环境变量 HF_TOKEN 未设置，无法上传到 Hugging Face.")
#         if not args.hf_repo_name:
#             raise SystemExit("[ERROR] 上传到 Hugging Face 需要 --hf_repo_name (格式 username/repo_name).")

#         create_hf_dataset_repo(args.hf_repo_name, hf_token, private=args.hf_private)

#         if not isinstance(processed, Dataset):
#             processed = Dataset.from_list(list(processed))
#         push_dataset_to_hf(processed, args.hf_repo_name, hf_token, private=args.hf_private)

#         # 上传 README.md & JSONL 到 repo 根目录（可选，方便查看）
#         upload_additional_files(args.out_dir, args.out_filename, args.hf_repo_name, hf_token)
#     else:
#         print("[DONE] 未选择上传到 Hugging Face，已在本地保存：", os.path.abspath(args.out_dir))

# if __name__ == "__main__":
#     main()

from huggingface_hub import HfApi
import os
api = HfApi(token=os.getenv("HF_TOKEN"))
api.upload_folder(
    folder_path="/home/zxd283/entropy/deepmath_13k",
    repo_id="Albert-CAC/13k",
    repo_type="dataset",
)
