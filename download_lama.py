"""Download LaMa ONNX model if not present."""
import os
import sys
import urllib.request

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MODEL_PATH = os.path.join(MODEL_DIR, "lama_fp32.onnx")
URL = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"
MIN_SIZE = 50_000_000  # model must be at least 50 MB


def download():
    if os.path.isfile(MODEL_PATH) and os.path.getsize(MODEL_PATH) > MIN_SIZE:
        sz = os.path.getsize(MODEL_PATH) // (1024 * 1024)
        print(f"LaMa model OK ({sz} MB), skipping download.")
        return True
    # Remove corrupt/incomplete file
    if os.path.isfile(MODEL_PATH):
        print("Existing model file is too small, re-downloading...")
        os.remove(MODEL_PATH)
    os.makedirs(MODEL_DIR, exist_ok=True)
    print("=" * 50)
    print("  Downloading LaMa AI model (~200 MB)...")
    print("  This only happens once.")
    print("=" * 50)
    try:
        req = urllib.request.Request(URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req) as resp:
            total = int(resp.headers.get("Content-Length", 0))
            downloaded = 0
            chunk_size = 1024 * 256  # 256 KB
            with open(MODEL_PATH, "wb") as f:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded * 100 // total
                        mb = downloaded // (1024 * 1024)
                        total_mb = total // (1024 * 1024)
                        print(f"\r  {pct}%  ({mb}/{total_mb} MB)", end="", flush=True)
        print()
        if os.path.getsize(MODEL_PATH) < MIN_SIZE:
            print(f"  ERROR: Downloaded file too small ({os.path.getsize(MODEL_PATH)} bytes)")
            os.remove(MODEL_PATH)
            return False
        sz = os.path.getsize(MODEL_PATH) // (1024 * 1024)
        print(f"  LaMa model downloaded successfully! ({sz} MB)")
        return True
    except Exception as exc:
        print(f"\n  Download failed: {exc}")
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
        return False


if __name__ == "__main__":
    ok = download()
    sys.exit(0 if ok else 1)
