#!/bin/bash
#
#SBATCH -A aiscii-conf                     # allocation/account
#SBATCH -p aiscii                     # partition/queue
#SBATCH --job-name=download_qwen_model  # job name (appears in squeue)
#SBATCH --cpus-per-task=64          # CPU cores
#SBATCH --mem=128G                  # RAM
#SBATCH --gres=gpu:1 
#SBATCH --time=48:00:00             # wall‑clock limit (adjust)
#SBATCH --output=%x-%j.out          # stdout+stderr → download_qwen_model-<jobid>.out
#SBATCH --error=%x-%j.err           # stderr → download_qwen_model-<jobid>.err

# Store the job ID
JOB_ID=$SLURM_JOB_ID

# Load your conda environment
cd ~/miniconda3
source bin/activate
source activate automl_env

# Set environment variables for better download performance
export HF_HUB_ENABLE_HF_TRANSFER=1

# Run the download script
python << 'EOF'
import os
from transformers import AutoModelForCausalLM, AutoTokenizer

# Model configuration
model_id = "Chaos0818/qwen2.5_7b_instruct_10k_3epoch_plan_sft_openthought114k"
save_dir = f"/scratch/pioneer/jobs/job.{os.environ.get('SLURM_JOB_ID', 'default')}.pioneer/qwen2.5_7b_instruct_10k_3epoch_plan_sft_openthought114k"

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
EOF

echo "Download job completed!"