
import os
import requests
from tqdm import tqdm

MODEL_DIR = "C:/Users/Pravin Mishra/LLM-temp/policy_chatbot/models"
MODEL_URL = "https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf/resolve/main/Phi-3-mini-4k-instruct-q4.gguf"
MODEL_PATH = os.path.join(MODEL_DIR, "phi-3-mini-4k-instruct-q4.gguf")

def download_model():
   
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    if os.path.exists(MODEL_PATH):
        print(f"✓ Model already exists at: {MODEL_PATH}")
        print(f"  Size: {os.path.getsize(MODEL_PATH) / (1024**3):.2f} GB")
        return True
    
    print(f"Downloading model from HuggingFace...")
    print(f"URL: {MODEL_URL}")
    print(f"Destination: {MODEL_PATH}")
    print("\nThis will download ~2.4 GB. Please wait...")
    
    try:
        response = requests.get(MODEL_URL, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(MODEL_PATH, 'wb') as f, tqdm(
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        print(f"\n✓ Model downloaded successfully!")
        print(f"  Location: {MODEL_PATH}")
        print(f"  Size: {os.path.getsize(MODEL_PATH) / (1024**3):.2f} GB")
        return True
        
    except Exception as e:
        print(f"\n✗ Error downloading model: {e}")
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Phi-3 Model Downloader for llama.cpp")
    print("=" * 60)
    
    success = download_model()
    
    if success:
        print("\n" + "=" * 60)
        print("Setup Complete! You can now run your chatbot.")
        print("=" * 60)
    else:
        print("\nPlease try again or download manually from:")
        print(MODEL_URL)
