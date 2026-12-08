"""PyTorch Dataset and DataCollator for fine-tuning baidu/Unlimited-SVG.

Matches `modeling_unlimitedsvg.py` and `infer_hf.py` exactly:
- Image preprocessing: EXIF transpose -> flatten alpha on white -> ImageOps.pad(..., (2048, 2048), BICUBIC, color=(127, 127, 127))
- Image normalization: (pixel / 255.0 - 0.5) / 0.5  (BasicImageTransform default)
- Prompt token layout:
    [bos_id=0] + [image_token_id=128815] * 1057 + encode(" SVG:" + prefix_svg) + encode(target_svg) + ([eos_id=1] if add_eos else [])
- Label layout:
    -100 on BOS, all 1057 image slots, " SVG:", and any prefix_svg tokens;
    supervised cross-entropy on target_svg tokens (and optional EOS).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset

IMAGE_SIZE = 2048
PATCH_GRID = 32
VISUAL_SLOTS = PATCH_GRID * (PATCH_GRID + 1) + 1  # 1057
IMAGE_TOKEN_ID = 128815
BOS_TOKEN_ID = 0
EOS_TOKEN_ID = 1
PAD_TOKEN_ID = 2
PROMPT_SUFFIX = " SVG:"


def flatten_alpha(image: Image.Image) -> Image.Image:
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def prepare_image_2048(image_path: Path) -> Image.Image:
    """Reproduce infer_hf.py's exact 2048x2048 gray-padded RGB canvas."""
    with Image.open(image_path) as img:
        img = ImageOps.exif_transpose(img)
        rgb = flatten_alpha(img)
        if rgb.size == (IMAGE_SIZE, IMAGE_SIZE):
            return rgb.copy()
        return ImageOps.pad(
            rgb,
            (IMAGE_SIZE, IMAGE_SIZE),
            method=Image.Resampling.BICUBIC,
            color=(127, 127, 127),
        )


def image_to_tensor(image: Image.Image, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    """Equivalent to BasicImageTransform(mean=(0.5,0.5,0.5), std=(0.5,0.5,0.5))."""
    arr = np.asarray(image, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()  # [3, 2048, 2048]
    return tensor.to(dtype=dtype)


def load_unlimited_svg_tokenizer(tokenizer_dir_or_file: Path):
    """Load the baidu/Unlimited-SVG fast tokenizer (compatible with tokenizers 0.15+ and 0.20+)."""
    from tokenizers import Tokenizer

    p = Path(tokenizer_dir_or_file)
    tok_json = p / "tokenizer.json" if p.is_dir() else p
    try:
        return Tokenizer.from_file(str(tok_json))
    except Exception:
        # Compatibility fallback for older `tokenizers` (< 0.20) when merges are stored as pairs.
        data = json.loads(tok_json.read_text(encoding="utf-8"))
        merges = data.get("model", {}).get("merges")
        if merges and isinstance(merges[0], list):
            data["model"]["merges"] = [" ".join(pair) for pair in merges]
        data.get("model", {}).pop("ignore_merges", None)
        return Tokenizer.from_str(json.dumps(data))


def make_encode_fn(tokenizer) -> Callable[[str], List[int]]:
    """Works with both HuggingFace AutoTokenizer and raw tokenizers.Tokenizer."""
    if hasattr(tokenizer, "encode"):
        # Distinguish transformers PreTrainedTokenizer vs rust tokenizers.Tokenizer
        sample = tokenizer.encode(" SVG:", add_special_tokens=False)
        if isinstance(sample, list):
            return lambda text: tokenizer.encode(text, add_special_tokens=False)
        return lambda text: tokenizer.encode(text, add_special_tokens=False).ids
    raise TypeError(f"Unsupported tokenizer type: {type(tokenizer)}")


def encode_sft_example(
    encode_fn: Callable[[str], List[int]],
    prefix_svg: str,
    target_svg: str,
    add_eos: bool = True,
    max_seq_len: int = 32768,
) -> Tuple[List[int], List[int], List[bool]]:
    """Construct exact input_ids, labels, and images_seq_mask matching modeling_unlimitedsvg.py."""
    # Match inference.py's exact encode_prompt: encode(" SVG:" + prefix_svg) as one string
    # so BPE boundaries at the "SVG:" -> "<svg" seam match inference identically!
    prompt_text = PROMPT_SUFFIX + prefix_svg
    prompt_ids = encode_fn(prompt_text)

    # Encode full text (prompt_text + target_svg) so the BPE boundary between prefix and target
    # matches contiguous autoregressive decoding cleanly.
    full_ids = encode_fn(prompt_text + target_svg)
    if full_ids[: len(prompt_ids)] == prompt_ids:
        target_ids = full_ids[len(prompt_ids) :]
    else:
        target_ids = encode_fn(target_svg)

    if add_eos:
        target_ids = target_ids + [EOS_TOKEN_ID]

    input_ids = [BOS_TOKEN_ID] + ([IMAGE_TOKEN_ID] * VISUAL_SLOTS) + prompt_ids + target_ids
    images_seq_mask = [False] + ([True] * VISUAL_SLOTS) + ([False] * (len(prompt_ids) + len(target_ids)))
    labels = ([-100] * (1 + VISUAL_SLOTS + len(prompt_ids))) + target_ids

    if len(input_ids) > max_seq_len:
        raise ValueError(
            f"Sequence length {len(input_ids)} exceeds max_seq_len={max_seq_len} "
            f"(prompt={1 + VISUAL_SLOTS + len(prompt_ids)}, target={len(target_ids)})"
        )
    return input_ids, labels, images_seq_mask


class UnlimitedSVGPortraitDataset(Dataset):
    """Dataset reading JSONL records produced by build_sft_datasets.py."""

    def __init__(
        self,
        jsonl_path: Path,
        dataset_root: Path,
        tokenizer,
        max_seq_len: int = 32768,
        image_dtype: torch.dtype = torch.bfloat16,
        task_filter: Optional[List[str]] = None,
    ):
        self.dataset_root = Path(dataset_root)
        self.encode_fn = make_encode_fn(tokenizer)
        self.max_seq_len = max_seq_len
        self.image_dtype = image_dtype

        self.records: List[Dict[str, Any]] = []
        with Path(jsonl_path).open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if task_filter and rec.get("task") not in task_filter:
                    continue
                if rec.get("total_tokens", 0) <= max_seq_len:
                    self.records.append(rec)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_path = self.dataset_root / rec["image"]
        pil_img = prepare_image_2048(img_path)
        img_tensor = image_to_tensor(pil_img, dtype=self.image_dtype)  # [3, 2048, 2048]

        prefix_svg = rec.get("prefix_svg", "")
        target_svg = rec["target_svg"]
        add_eos = bool(rec.get("add_eos", True))

        input_ids, labels, images_seq_mask = encode_sft_example(
            self.encode_fn,
            prefix_svg=prefix_svg,
            target_svg=target_svg,
            add_eos=add_eos,
            max_seq_len=self.max_seq_len,
        )
        return {
            "sample_id": rec["sample_id"],
            "task": rec["task"],
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "images_seq_mask": torch.tensor(images_seq_mask, dtype=torch.bool),
            "image_ori": img_tensor,  # [3, 2048, 2048]
        }


@dataclass
class UnlimitedSVGDataCollator:
    pad_token_id: int = PAD_TOKEN_ID
    image_dtype: torch.dtype = torch.bfloat16

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        max_len = max(f["input_ids"].shape[0] for f in features)
        bsz = len(features)

        input_ids = torch.full((bsz, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
        labels = torch.full((bsz, max_len), -100, dtype=torch.long)
        images_seq_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

        images = []
        spatial_crops = []
        for i, f in enumerate(features):
            n = f["input_ids"].shape[0]
            input_ids[i, :n] = f["input_ids"]
            attention_mask[i, :n] = 1
            labels[i, :n] = f["labels"]
            images_seq_mask[i, :n] = f["images_seq_mask"]
            # modeling_unlimitedsvg.py expects images=[(patches, image_ori), ...] per batch item
            # where patches is an all-zero dummy tensor when crop_mode=False
            no_crops = torch.zeros((1, 3, 1, 1), dtype=self.image_dtype)
            image_ori = f["image_ori"].unsqueeze(0)  # [1, 3, 2048, 2048]
            images.append((no_crops, image_ori))
            spatial_crops.append([1, 1])

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "images": images,
            "images_seq_mask": images_seq_mask,
            "images_spatial_crop": torch.tensor(spatial_crops, dtype=torch.long),
        }
