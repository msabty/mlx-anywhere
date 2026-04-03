"""
Core streaming conversion pipeline.

Converts HuggingFace safetensors models to MLX quantized format
by processing one shard at a time — peak RAM ≈ largest shard, not full model.
Runs on any hardware (no Apple Silicon or MLX required).
"""

import gc
import glob
import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np

from .quantize import quantize
from .sanitize import sanitize


# Patterns that skip quantization (keep full precision)
_SKIP_PATTERNS = [
    "vision_tower", "vision_model", "image_encoder", "visual",
    "audio_tower", "audio_model",
    "embed_tokens", "embeddings",
    "norm", "ln_", "layer_norm",
    "lm_head",
    "embed_vision", "embed_audio",
    "scalar", "router",
]


def _should_quantize(name: str, arr: np.ndarray, group_size: int) -> bool:
    name_l = name.lower()
    if any(p in name_l for p in _SKIP_PATTERNS):
        return False
    if not np.issubdtype(arr.dtype, np.floating):
        return False
    if arr.ndim == 2 and arr.shape[-1] % group_size == 0:
        return True
    # 3D stacked experts: (num_experts, out, in)
    if arr.ndim == 3 and "experts" in name_l and arr.shape[-1] % group_size == 0:
        return True
    return False


def _bf16_bytes_to_f32(data: bytes, shape: tuple) -> np.ndarray:
    """Convert raw bfloat16 bytes to float32 numpy array."""
    u16 = np.frombuffer(data, dtype=np.uint16)
    f32 = (u16.astype(np.uint32) << 16).view(np.float32)
    return f32.reshape(shape)


def _load_shard(path: Path) -> dict[str, np.ndarray]:
    """
    Load a safetensors shard to float32 numpy arrays.
    Handles bfloat16 without requiring PyTorch.
    Reads the raw binary format directly.
    """
    _DTYPE_MAP = {
        "F64": np.float64, "F32": np.float32, "F16": np.float16,
        "I64": np.int64,   "I32": np.int32,   "I16": np.int16,
        "I8":  np.int8,    "U8":  np.uint8,    "BOOL": np.bool_,
        "U16": np.uint16,  "U32": np.uint32,   "U64": np.uint64,
    }

    with open(path, "rb") as fh:
        header_size = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(header_size))
        data_start = 8 + header_size
        fh.seek(data_start)
        data = fh.read()

    result = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        dtype_str = meta["dtype"]
        shape = tuple(meta["shape"])
        start, end = meta["data_offsets"]
        raw = data[start:end]

        if dtype_str == "BF16":
            arr = _bf16_bytes_to_f32(raw, shape)
        else:
            np_dtype = _DTYPE_MAP.get(dtype_str, np.float32)
            arr = np.frombuffer(raw, dtype=np_dtype).reshape(shape)
            if np.issubdtype(arr.dtype, np.floating):
                arr = arr.astype(np.float32)

        result[key] = arr

    return result


def _save_shard(path: Path, tensors: dict[str, np.ndarray]) -> None:
    """Save tensors as MLX-format safetensors."""
    from safetensors.numpy import save_file
    save_file(tensors, str(path), metadata={"format": "mlx"})


def _process_shard(
    src: Path,
    dst: Path,
    shard_name: str,
    group_size: int,
    bits: int,
    model_type: str,
    weight_map: dict,
) -> None:
    size_gb = src.stat().st_size / 1e9
    print(f"  [{shard_name}] Loading {size_gb:.1f} GB...")

    raw = _load_shard(src)
    tensors = sanitize(raw, model_type)
    del raw
    gc.collect()

    out = {}
    n_q = n_fp = 0

    for name, arr in tensors.items():
        prefix = name[:-len(".weight")] if name.endswith(".weight") else name

        if _should_quantize(name, arr, group_size):
            if arr.ndim == 3:
                # Stacked experts: flatten to 2D, quantize, reshape back
                n_exp, out_dim, in_dim = arr.shape
                flat = arr.reshape(n_exp * out_dim, in_dim)
                q_w, scales, biases = quantize(flat, group_size, bits)
                out[name]               = q_w.reshape(n_exp, out_dim, q_w.shape[-1])
                out[f"{prefix}.scales"] = scales.reshape(n_exp, out_dim, scales.shape[-1])
                out[f"{prefix}.biases"] = biases.reshape(n_exp, out_dim, biases.shape[-1])
            else:
                q_w, scales, biases = quantize(arr, group_size, bits)
                out[name]               = q_w
                out[f"{prefix}.scales"] = scales
                out[f"{prefix}.biases"] = biases

            weight_map[name]               = shard_name
            weight_map[f"{prefix}.scales"] = shard_name
            weight_map[f"{prefix}.biases"] = shard_name
            n_q += 1
        else:
            # Keep full precision — store as float32 (MLX loads fp32 fine)
            out[name] = arr.astype(np.float32)
            weight_map[name] = shard_name
            n_fp += 1

    print(f"  [{shard_name}] Quantized: {n_q} | Full precision: {n_fp}")
    _save_shard(dst / shard_name, out)

    del tensors, out
    gc.collect()


def convert(
    hf_path: str,
    mlx_path: str,
    bits: int = 4,
    group_size: int = 64,
    upload_repo: Optional[str] = None,
) -> None:
    """
    Convert a HuggingFace model to MLX quantized format.

    Args:
        hf_path:     HF model ID (e.g. 'google/gemma-4-26B-A4B-it') or local path.
        mlx_path:    Output directory for the MLX model.
        bits:        Quantization bits (4 or 8). Default: 4.
        group_size:  Quantization group size (32, 64, 128). Default: 64.
        upload_repo: Optional HF repo to upload result to.
    """
    hf_path = Path(hf_path).expanduser()
    mlx_path = Path(mlx_path).expanduser()
    mlx_path.mkdir(parents=True, exist_ok=True)

    if not hf_path.exists():
        from huggingface_hub import snapshot_download
        print(f"Downloading {hf_path}...")
        hf_path = Path(snapshot_download(str(hf_path)))
        print(f"Downloaded to {hf_path}\n")

    # Detect model type
    model_type = ""
    config_file = hf_path / "config.json"
    if config_file.exists():
        with open(config_file) as f:
            model_type = json.load(f).get("model_type", "")

    print(f"Source:      {hf_path}")
    print(f"Destination: {mlx_path}")
    print(f"Model type:  {model_type or 'unknown'}")
    print(f"Quantization: {bits}-bit, group_size={group_size}\n")

    index_file  = hf_path / "model.safetensors.index.json"
    single_file = hf_path / "model.safetensors"
    weight_map  = {}

    if index_file.exists():
        with open(index_file) as f:
            idx = json.load(f)
        shards = list(dict.fromkeys(idx["weight_map"].values()))
        print(f"Found {len(shards)} shards\n")
        for i, shard in enumerate(shards):
            print(f"[{i+1}/{len(shards)}] {shard}")
            _process_shard(hf_path / shard, mlx_path, shard, group_size, bits, model_type, weight_map)
    elif single_file.exists():
        print("Single shard model\n")
        _process_shard(single_file, mlx_path, "model.safetensors", group_size, bits, model_type, weight_map)
    else:
        raise FileNotFoundError(f"No safetensors files found in {hf_path}")

    # Write index
    total_size = sum((mlx_path / s).stat().st_size for s in dict.fromkeys(weight_map.values()))
    with open(mlx_path / "model.safetensors.index.json", "w") as f:
        json.dump({"metadata": {"total_size": total_size}, "weight_map": dict(sorted(weight_map.items()))}, f, indent=4)

    # Copy config + tokenizer files
    print("\nCopying config and tokenizer files...")
    for pattern in ["*.json", "*.py", "*.txt", "*.model", "*.tiktoken"]:
        for src in glob.glob(str(hf_path / pattern)):
            name = Path(src).name
            if name == "model.safetensors.index.json":
                continue
            shutil.copy(src, mlx_path)

    for item in hf_path.iterdir():
        if item.is_dir():
            dest = mlx_path / item.name
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(item, dest)

    # Patch config with quantization metadata
    if config_file.exists():
        with open(config_file) as f:
            cfg = json.load(f)
        quant = {"group_size": group_size, "bits": bits, "mode": "affine"}
        cfg["quantization"] = quant
        cfg["quantization_config"] = quant
        with open(mlx_path / "config.json", "w") as f:
            json.dump(cfg, f, indent=2)

    total_gb = sum(f.stat().st_size for f in mlx_path.rglob("*.safetensors")) / 1e9
    print(f"\nDone! {mlx_path}")
    print(f"Total size: {total_gb:.1f} GB")

    if upload_repo:
        from huggingface_hub import HfApi
        print(f"\nUploading to {upload_repo}...")
        api = HfApi()
        api.create_repo(upload_repo, exist_ok=True)
        api.upload_folder(folder_path=str(mlx_path), repo_id=upload_repo)
        print("Upload complete.")
