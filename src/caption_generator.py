"""
caption_generator.py — Pipeline orchestration for CaptionCrafters.

Ties together frame extraction and Fireworks API calls into a single
callable for processing one video end-to-end.
"""

import os
import json
import time
from pathlib import Path

from .video_utils import extract_keyframes, get_video_metadata
from .fireworks_client import FireworksClient, CAPTION_STYLES


def process_video(video_path: str, fw_client: FireworksClient, num_frames: int = 3) -> dict | None:
    """
    Full pipeline for a single video file.

    Steps:
        1. Extract keyframes from video
        2. Get factual base caption via Fireworks Vision LLM
        3. Generate 4 styled captions via Fireworks Text LLM

    Args:
        video_path: Path to the video file.
        fw_client: Initialized FireworksClient instance.
        num_frames: Number of keyframes to extract (default 3).

    Returns:
        Dict with video metadata and all captions, or None on failure.
    """
    video_name = os.path.basename(video_path)
    print(f"\n▶ Processing: {video_name}")

    try:
        # Step 1 — Frame extraction
        t0 = time.time()
        frames = extract_keyframes(video_path, num_frames=num_frames)
        if not frames:
            print(f"  ✗ No frames extracted from {video_name}. Skipping.")
            return None
        print(f"  ✓ Extracted {len(frames)} frames ({time.time() - t0:.1f}s)")

        # Step 2 — Base caption (Vision LLM)
        t1 = time.time()
        base_caption = fw_client.get_visual_context(frames)
        print(f"  ✓ Base caption: \"{base_caption[:80]}...\" ({time.time() - t1:.1f}s)")

        # Step 3 — Styled captions (Text LLM × 4)
        t2 = time.time()
        styled = fw_client.get_styled_captions(base_caption)
        print(f"  ✓ Generated {len(styled)} styled captions ({time.time() - t2:.1f}s)")

        return {
            "video_file": video_name,
            "base_description": base_caption,
            "captions": styled,
            "processing_time_seconds": round(time.time() - t0, 2),
        }

    except Exception as e:
        print(f"  ✗ Error processing {video_name}: {e}")
        return None


def process_video_folder(
    folder_path: str,
    fw_client: FireworksClient,
    output_path: str = "outputs/final_captions.json",
    num_frames: int = 3,
) -> list[dict]:
    """
    Batch-process all video files in a folder.

    Args:
        folder_path: Directory containing input video files.
        fw_client: Initialized FireworksClient instance.
        output_path: Where to save the final JSON results.
        num_frames: Frames per video to extract.

    Returns:
        List of result dicts (one per video).
    """
    supported_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    video_files = [
        f for f in Path(folder_path).iterdir()
        if f.suffix.lower() in supported_exts
    ]

    if not video_files:
        print(f"No video files found in: {folder_path}")
        return []

    print(f"\n🎬 Found {len(video_files)} video(s) in {folder_path}")
    results = []

    for video_path in sorted(video_files):
        result = process_video(str(video_path), fw_client, num_frames=num_frames)
        if result:
            results.append(result)

    # Save to JSON
    if results:
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\n✅ Results saved to: {output_path}")

    return results


def format_results_table(results: list[dict]) -> str:
    """
    Format results as a readable text table for terminal output.
    """
    lines = []
    for r in results:
        lines.append(f"\n{'═' * 60}")
        lines.append(f"  📹 {r['video_file']}")
        lines.append(f"  📝 Base: {r['base_description']}")
        lines.append(f"{'─' * 60}")
        for style_key, caption in r["captions"].items():
            cfg = CAPTION_STYLES.get(style_key, {})
            label = cfg.get("label", style_key)
            emoji = cfg.get("emoji", "•")
            lines.append(f"  {emoji} [{label}]: {caption}")
    lines.append(f"\n{'═' * 60}")
    return "\n".join(lines)
