import os
from huggingface_hub import snapshot_download

# 1. Create a portable cache folder
PORTABLE_CACHE = "./offline_hf_cache"
os.environ["HF_HOME"] = PORTABLE_CACHE

print("Downloading models directly. This bypasses PyTorch and Triton checks.\n")

# 2. Download the Main Model
print("Downloading Falcon-OCR (Main Model)...")
snapshot_download(
    repo_id="tiiuae/Falcon-OCR",
    cache_dir=PORTABLE_CACHE
)

# 3. Download the Secondary Model (Layout Detector)
# Falcon-OCR's generate_with_layout() lazily loads PP-DocLayoutV3.
print("\nDownloading PP-DocLayoutV3 (Layout Model)...")
snapshot_download(
    repo_id="PaddlePaddle/PP-DocLayoutV3_safetensors", 
    cache_dir=PORTABLE_CACHE
)

# (Optional backup just in case it looks for the non-safetensor version)
snapshot_download(
    repo_id="PaddlePaddle/PP-DocLayoutV3", 
    cache_dir=PORTABLE_CACHE
)

print(f"\n✅ Success! All files are saved in the '{PORTABLE_CACHE}' folder.")
print("Copy this entire folder to a USB drive for your offline machine.")