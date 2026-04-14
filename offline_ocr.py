import os
import glob
import torch
from PIL import Image
from pdf2image import convert_from_path
from transformers import AutoModelForCausalLM

# =================================================================
# 1. OFFLINE CONFIGURATION
# =================================================================
os.environ["HF_HOME"] = "./offline_hf_cache"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

# =================================================================
# 2. DEVICE & DTYPE CHECK (GPU vs CPU)
# =================================================================
if torch.cuda.is_available():
    device = "cuda"
    dtype = torch.float16
    print(f"🚀 GPU detected: {torch.cuda.get_device_name(0)}")
else:
    device = "cpu"
    dtype = torch.float32  # CPUs handle float32 much better than float16
    print("⚠️ No GPU found. Falling back to CPU. (Note: This will be significantly slower)")

# =================================================================
# 3. LOCAL FILE PATH TO IMAGE/PDF
# =================================================================
file_path = "dummy.png" 

if not os.path.exists(file_path):
    print(f"Error: File not found at '{file_path}'.")
    exit()

# =================================================================
# 4. AUTO-LOCATE THE RAW MODEL FILES
# =================================================================
print("Locating physical model files...")
search_path = os.path.join(".", "offline_hf_cache", "models--tiiuae--Falcon-OCR", "snapshots", "*")
snapshot_folders = glob.glob(search_path)

if not snapshot_folders:
    print("Error: Could not find model files. Check your offline_hf_cache folder.")
    exit()

LOCAL_MODEL_DIR = snapshot_folders[0] 
print(f"Found model files at: {LOCAL_MODEL_DIR}\n")

# =================================================================
# 5. LOAD MODEL DIRECTLY FROM FOLDER
# =================================================================
print(f"Loading Falcon-OCR onto {device.upper()}...")
model = AutoModelForCausalLM.from_pretrained(
    LOCAL_MODEL_DIR,             
    local_files_only=True,       
    trust_remote_code=True,
    torch_dtype=dtype,
    # "auto" uses Accelerate to balance across GPUs; 
    # for CPU-only, we map specifically to the device.
    device_map={"": device} 
)
print("Model loaded successfully!\n")

# =================================================================
# 6. HANDLE PDF VS IMAGE
# =================================================================
file_ext = os.path.splitext(file_path)[1].lower()
images = []

if file_ext == '.pdf':
    print(f"PDF detected. Converting '{file_path}'...")
    try:
        images = convert_from_path(file_path)
    except Exception as e:
        print(f"PDF Conversion Failed. Error: {e}")
        exit()
else:
    images = [Image.open(file_path).convert("RGB")]

# =================================================================
# 7. EXTRACT LAYOUTS
# =================================================================
for i, img in enumerate(images):
    img = img.convert("RGB")
    
    print(f"\n" + "="*50)
    print(f"--- RESULTS FOR PAGE {i+1} ---")
    print("="*50)
    
    # Falcon-OCR usually handles the internal tensor movement 
    # but generate_with_layout is the specific method for this model
    complex_output = model.generate_with_layout(img)
    
    if isinstance(complex_output, list):
        print(complex_output[0])
    else:
        print(complex_output)