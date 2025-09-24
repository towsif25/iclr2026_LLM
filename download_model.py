import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# Model configuration
model_id = "Chaos0818/qwen2.5_7b_instruct_10k_3epoch_plan_sft_openthought114k"
save_dir = f"/scratch/pioneer/jobs/job.2820035.pioneer/qwen2.5_7b_instruct_10k_3epoch_plan_sft_openthought114k"

# Create directory if it doesn't exist
os.makedirs(save_dir, exist_ok=True)

print(f"Downloading model: {model_id}")
print(f"Saving to: {save_dir}")

try:
    # Download tokenizer
    print("Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    
    # Download model
    print("Downloading model (this may take a while)...")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, 
        trust_remote_code=True,
        torch_dtype="auto"
    )
    
    # Save to scratch path
    print("Saving tokenizer...")
    tokenizer.save_pretrained(save_dir)
    
    print("Saving model...")
    model.save_pretrained(save_dir)
    
    print(f"✓ Model successfully downloaded and saved to {save_dir}")
    
    # Verify the download
    print("\nVerifying download:")
    files = os.listdir(save_dir)
    print(f"Files saved: {files}")
    
    # Check total size
    total_size = sum(os.path.getsize(os.path.join(save_dir, f)) 
                    for f in files if os.path.isfile(os.path.join(save_dir, f)))
    print(f"Total size: {total_size / (1024**3):.2f} GB")

except Exception as e:
    print(f"✗ Error downloading model: {e}")
    raise