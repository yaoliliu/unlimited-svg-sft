"""Inference & validation script for LoRA-finetuned baidu/Unlimited-SVG checkpoints.

Supports:
1. Standard single-pass generation (`<image> SVG:` -> `<svg ...>...</svg>`)
2. Prefix-conditioned continuation (`<image> SVG:` + prefix_svg -> remaining stages + `</svg>`)

Example usage on GPU server:
    CUDA_VISIBLE_DEVICES=0 python3 training/eval_generate.py \
      --model-path /path/to/baidu/Unlimited-SVG \
      --lora-path checkpoints/unlimited-svg-portraits-lora/best \
      --image /path/to/unlimited-svg-portrait-sft/images/ref_2048/yao_517.png \
      --output-svg eval_out/yao_517_pred.svg
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
from xml.etree import ElementTree as ET

import torch
from peft import PeftModel

from dataset_loader import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    IMAGE_TOKEN_ID,
    PROMPT_SUFFIX,
    VISUAL_SLOTS,
    image_to_tensor,
    make_encode_fn,
    prepare_image_2048,
)
from train_lora_sft import load_unlimited_svg_model


@torch.inference_mode()
def generate_svg(
    model,
    tokenizer,
    image_path: Path,
    device: torch.device,
    prefix_svg: str = "",
    max_new_tokens: int = 30000,
    temperature: float = 0.0,
) -> str:
    encode_fn = make_encode_fn(tokenizer)
    prompt_ids = encode_fn(PROMPT_SUFFIX + prefix_svg)
    ids = [BOS_TOKEN_ID] + ([IMAGE_TOKEN_ID] * VISUAL_SLOTS) + prompt_ids
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    image_mask = input_ids == IMAGE_TOKEN_ID

    pil_img = prepare_image_2048(image_path)
    image_ori = image_to_tensor(pil_img, dtype=torch.bfloat16).unsqueeze(0).to(device)
    no_crops = torch.zeros((1, 3, 1, 1), dtype=torch.bfloat16, device=device)
    images = [(no_crops, image_ori)]
    spatial = torch.tensor([[1, 1]], dtype=torch.long)

    gen_kwargs = dict(
        max_new_tokens=max_new_tokens,
        eos_token_id=EOS_TOKEN_ID,
        no_repeat_ngram_size=0,
        repetition_penalty=1.0,
        use_cache=True,
    )
    if temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=temperature)
    else:
        gen_kwargs.update(do_sample=False)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        out_ids = model.generate(
            input_ids=input_ids,
            images=images,
            images_seq_mask=image_mask,
            images_spatial_crop=spatial,
            **gen_kwargs,
        )

    new_ids = out_ids[0, input_ids.shape[1] :].tolist()
    decoded = tokenizer.decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    return prefix_svg + decoded


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora-path", default=None, help="Optional PEFT LoRA adapter dir; omit for base model eval")
    parser.add_argument("--image", required=True)
    parser.add_argument("--prefix-svg-file", default=None)
    parser.add_argument("--output-svg", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=30000)
    parser.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_unlimited_svg_model(args.model_path, device)
    if args.lora_path:
        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

    prefix = Path(args.prefix_svg_file).read_text(encoding="utf-8") if args.prefix_svg_file else ""
    raw = generate_svg(
        model,
        tokenizer,
        Path(args.image),
        device=device,
        prefix_svg=prefix,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
    )

    out_path = Path(args.output_svg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.with_suffix(".raw.txt").write_text(raw, encoding="utf-8")

    match = re.search(r"<svg\b.*?</svg>", raw, re.DOTALL)
    if match:
        svg = match.group()
        ET.fromstring(svg)
        out_path.write_text(svg, encoding="utf-8")
        print(f"Saved valid SVG ({len(svg):,} chars) -> {out_path}")
    else:
        print(f"Warning: SVG did not close </svg>; raw output saved -> {out_path.with_suffix('.raw.txt')}")


if __name__ == "__main__":
    main()
