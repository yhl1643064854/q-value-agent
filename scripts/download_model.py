"""Download and verify models for the Q-Value Agent project.

Usage:
    # Download Qwen2.5-7B-Instruct (for Agent backbone):
    python scripts/download_model.py --model qwen2.5-7b

    # Download Qwen2.5-1.5B-Instruct (for Q-value model):
    python scripts/download_model.py --model qwen2.5-1.5b

    # Download both:
    python scripts/download_model.py --model all
"""

import argparse
import os
import sys
from pathlib import Path

MODEL_MAP = {
    "qwen2.5-7b": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "phi-1.5": "microsoft/phi-1_5",
}


def download_model(model_name: str, cache_dir: str = None):
    """Download a model from HuggingFace."""
    if model_name not in MODEL_MAP:
        print(f"Unknown model: {model_name}")
        print(f"Available models: {list(MODEL_MAP.keys())}")
        return

    model_id = MODEL_MAP[model_name]
    print(f"Downloading {model_id}...")
    print(f"This may take a while depending on your network speed.\n")

    try:
        from huggingface_hub import snapshot_download
        path = snapshot_download(
            repo_id=model_id,
            cache_dir=cache_dir,
            resume_download=True,
        )
        print(f"\nModel downloaded to: {path}")

        # Quick verification
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        print(f"Tokenizer loaded successfully. Vocab size: {tokenizer.vocab_size}")

    except ImportError:
        print("Please install huggingface_hub: pip install huggingface_hub")
    except Exception as e:
        print(f"Download failed: {e}")
        print("\nIf you're in China, try setting a mirror:")
        print("  export HF_ENDPOINT=https://hf-mirror.com")
        print("  python scripts/download_model.py --model qwen2.5-7b")


def check_gpu():
    """Check GPU availability and VRAM."""
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_mem / 1024**3
            print(f"GPU: {gpu_name} ({vram:.1f} GB VRAM)")
            if vram < 8:
                print("WARNING: Less than 8GB VRAM. Qwen2.5-7B 4-bit may be tight.")
            elif vram < 16:
                print("OK: 4-bit quantization recommended for this GPU.")
            else:
                print("OK: Enough VRAM for full or quantized models.")
        else:
            print("WARNING: No CUDA GPU detected. Local model inference will be very slow.")
    except ImportError:
        print("PyTorch not installed yet.")


def main():
    parser = argparse.ArgumentParser(description="Download models for Q-Value Agent")
    parser.add_argument("--model", choices=list(MODEL_MAP.keys()) + ["all"],
                        default="qwen2.5-7b", help="Which model to download")
    parser.add_argument("--cache_dir", default=None, help="Custom cache directory")
    parser.add_argument("--check", action="store_true", help="Only check GPU status")
    args = parser.parse_args()

    print("=" * 50)
    print("Q-Value Agent - Model Setup")
    print("=" * 50)

    check_gpu()

    if args.check:
        return

    if args.model == "all":
        for name in ["qwen2.5-7b", "qwen2.5-1.5b"]:
            print(f"\n{'='*50}")
            download_model(name, args.cache_dir)
    else:
        download_model(args.model, args.cache_dir)

    print("\nDone! You can now run:")
    print("  python scripts/test_agent.py --mode env    # Test environment (no model needed)")
    print("  python scripts/test_agent.py --mode agent   # Test with local model")


if __name__ == "__main__":
    main()
