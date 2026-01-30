import os
from huggingface_hub import snapshot_download

# Define where you want to store the model
target_dir = "../models/all-MiniLM-L6-v2"

if not os.path.exists(target_dir):
    os.makedirs(target_dir)

print(f"Downloading full model snapshot to {target_dir}...")
# This downloads all required files (config.json, pytorch_model.bin, etc.)
snapshot_download(
    repo_id="sentence-transformers/all-MiniLM-L6-v2",
    local_dir=target_dir,
    local_dir_use_symlinks=False
)
print("Download complete. You can now disconnect from the internet.")
