"""Turn an MLX affine-quantized checkpoint (the EDITH-Tiny v4 model shipped in the app) back into a
plain float32 Hugging Face checkpoint, so the production model can be scored with the same harness.

MLX affine quantization, per group of `group_size` values along the last axis:
    w = q * scale + bias,  q packed as uint32 words (32 // bits values per word, little-endian).

    python dequant_mlx.py <mlx_dir> <out_dir>
"""
import json
import os
import shutil
import sys

import numpy as np
from safetensors.numpy import load_file, save_file


def unpack(q, bits):
    per = 32 // bits
    mask = (1 << bits) - 1
    q = q.astype(np.uint32)
    parts = [(q >> (bits * i)) & mask for i in range(per)]
    return np.stack(parts, axis=-1).reshape(*q.shape[:-1], q.shape[-1] * per)


def main(src, dst):
    cfg = json.load(open(os.path.join(src, "config.json")))
    qc = cfg.get("quantization") or cfg.get("quantization_config")
    gs, bits = qc["group_size"], qc["bits"]
    tensors = load_file(os.path.join(src, "model.safetensors"))
    out = {}
    for k, v in tensors.items():
        if k.endswith(".scales") or k.endswith(".biases"):
            continue
        base = k[: -len(".weight")] if k.endswith(".weight") else None
        if base and base + ".scales" in tensors:
            q = unpack(v, bits).astype(np.float32)
            s = tensors[base + ".scales"].astype(np.float32)
            b = tensors[base + ".biases"].astype(np.float32)
            rows, cols = q.shape
            q = q.reshape(rows, cols // gs, gs)
            w = q * s[..., None] + b[..., None]
            out[k] = w.reshape(rows, cols).astype(np.float32)
        else:
            out[k] = v.astype(np.float32)
    os.makedirs(dst, exist_ok=True)
    save_file(out, os.path.join(dst, "model.safetensors"), metadata={"format": "pt"})
    cfg.pop("quantization", None)
    cfg.pop("quantization_config", None)
    cfg["torch_dtype"] = "float32"
    json.dump(cfg, open(os.path.join(dst, "config.json"), "w"), indent=2)
    for f in os.listdir(src):
        if f.startswith("tokenizer") or f in ("chat_template.jinja", "generation_config.json", "special_tokens_map.json"):
            shutil.copy(os.path.join(src, f), dst)
    print("wrote", dst, len(out), "tensors")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
