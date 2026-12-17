#!/usr/bin/env python3
"""Convert a PyTorch checkpoint (pytorch_model.bin) to model.safetensors.

Candle can read most .bin files directly, but some checkpoints use pickle
features that Candle's reader does not support. This script is an escape hatch.

Usage:
    python scripts/convert_to_safetensors.py models/bge-m3

Requires: pip install torch safetensors
"""
import argparse
import os
import sys


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", help="directory containing pytorch_model.bin")
    parser.add_argument("--input", default="pytorch_model.bin")
    parser.add_argument("--output", default="model.safetensors")
    args = parser.parse_args()

    try:
        import torch
        from safetensors.torch import save_file
    except ImportError:
        print("Please install dependencies: pip install torch safetensors", file=sys.stderr)
        return 1

    src = os.path.join(args.model_dir, args.input)
    dst = os.path.join(args.model_dir, args.output)
    if not os.path.isfile(src):
        print(f"not found: {src}", file=sys.stderr)
        return 1

    print(f"loading {src} ...")
    obj = torch.load(src, map_location="cpu")
    if isinstance(obj, dict) and "state_dict" in obj and isinstance(obj["state_dict"], dict):
        obj = obj["state_dict"]
    if not isinstance(obj, dict):
        print("checkpoint does not contain a state_dict", file=sys.stderr)
        return 1

    tensors = {}
    for key, value in obj.items():
        if not torch.is_tensor(value):
            continue
        # .clone() breaks shared storage, which safetensors refuses to serialize.
        tensors[key] = value.detach().contiguous().clone()

    print(f"writing {dst} ({len(tensors)} tensors) ...")
    save_file(tensors, dst, metadata={"format": "pt"})
    print("done; keep or remove pytorch_model.bin (safetensors is preferred)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
