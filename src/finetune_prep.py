"""
finetune_prep.py — Synthetic training data generator for CaptionCrafters.

Generates a JSONL file in Fireworks-compatible ChatML format that can be
uploaded to Fireworks to fine-tune a LoRA adapter on Llama 3.2 3B.

Usage:
    python -m src.finetune_prep --num-examples 50 --output data/synthetic_finetune.jsonl
"""

import json
import os
import argparse
import time
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()


def example_to_jsonl_record(example: dict, style_key: str) -> dict:
    """
    Convert a single synthetic example into a Fireworks JSONL training record
    for a specific style.

    Each record teaches the model: given a base caption and style → produce caption.
    """
    from src.fireworks_client import CAPTION_STYLES

    style_cfg = CAPTION_STYLES[style_key]
    system_prompt = style_cfg["system_prompt"]

    return {
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Video scene: {example['base_caption']}"},
            {"role": "assistant", "content": example[style_key]},
        ]
    }


def generate_dataset(
    num_examples: int = 50,
    output_path: str = "data/synthetic_finetune.jsonl",
    api_key: str | None = None,
    generator_model: str | None = None,
):
    """
    Generate synthetic training examples and save to JSONL.

    Args:
        num_examples: Number of unique base scenarios to generate.
        output_path: Where to write the JSONL file.
        api_key: Fireworks API key (falls back to env var).
        generator_model: Specific model to generate synthetic data (e.g. accounts/fireworks/models/kimi-k2p6).
    """
    from src.fireworks_client import FireworksClient, CAPTION_STYLES

    fw = FireworksClient(api_key=api_key)
    style_keys = list(CAPTION_STYLES.keys())

    Path(os.path.dirname(output_path)).mkdir(parents=True, exist_ok=True)
    records = []
    failed = 0

    print(f"\n🤖 Generating {num_examples} synthetic training examples using model:")
    # Retrieve active model display name
    active_model = generator_model or os.getenv(
        "FIREWORKS_GENERATOR_MODEL",
        "accounts/fireworks/models/kimi-k2p6"
    )
    print(f"   👉 {active_model}")
    print(f"   Each example → {len(style_keys)} JSONL records (one per style)")
    print(f"   Expected output: ~{num_examples * len(style_keys)} records\n")

    for i in range(num_examples):
        try:
            example = fw.generate_synthetic_example(generator_model=generator_model)
            for style_key in style_keys:
                if style_key in example and example.get("base_caption"):
                    record = example_to_jsonl_record(example, style_key)
                    records.append(record)
            print(f"  [{i + 1}/{num_examples}] ✓ {example.get('base_caption', '')[:60]}...")

        except Exception as e:
            print(f"  [{i + 1}/{num_examples}] ✗ Failed: {e}")
            failed += 1

        # Small delay to avoid rate limiting
        if i < num_examples - 1:
            time.sleep(0.5)

    # Write JSONL
    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\n✅ Done! Saved {len(records)} records to: {output_path}")
    print(f"   Failed: {failed}/{num_examples}")
    print(f"\n📋 Next steps:")
    print(f"   1. Upload {output_path} to Fireworks dashboard")
    print(f"   2. Launch LoRA fine-tuning on llama-v3p2-3b-instruct")
    print(f"   3. Set FIREWORKS_FINETUNED_MODEL=<your-endpoint> in .env")

    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate synthetic fine-tuning data for CaptionCrafters"
    )
    parser.add_argument(
        "--num-examples", type=int, default=50,
        help="Number of unique video scenarios to generate (default: 50)"
    )
    parser.add_argument(
        "--output", type=str, default="data/synthetic_finetune.jsonl",
        help="Output JSONL file path"
    )
    parser.add_argument(
        "--model", type=str, default="accounts/fireworks/models/kimi-k2p6",
        help="Model ID to use for synthetic generation (default: accounts/fireworks/models/kimi-k2p6)"
    )
    args = parser.parse_args()

    generate_dataset(
        num_examples=args.num_examples,
        output_path=args.output,
        generator_model=args.model
    )

