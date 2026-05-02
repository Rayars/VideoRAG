from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src.keyframe_extractor import extract_keyframes
from src.ocr_engine import run_ocr


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Keyframe extraction + OCR pipeline")
    parser.add_argument("--video", required=True, help="Input video path")
    parser.add_argument("--output-dir", default="outputs", help="Base output directory")
    parser.add_argument("--sample-every-sec", type=float, default=2.0)
    parser.add_argument("--scene-threshold", type=float, default=0.35)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--ocr-lang", default="eng+chi_sim")
    return parser


def main() -> None:
    args = build_parser().parse_args()

    base_output = Path(args.output_dir)
    keyframe_dir = base_output / "keyframes"
    keyframe_dir.mkdir(parents=True, exist_ok=True)

    keyframes = extract_keyframes(
        video_path=args.video,
        output_dir=str(keyframe_dir),
        sample_every_sec=args.sample_every_sec,
        scene_threshold=args.scene_threshold,
        max_frames=args.max_frames,
    )

    rows = []
    for item in keyframes:
        text = run_ocr(item.frame_path, lang=args.ocr_lang)
        rows.append(
            {
                "frame": Path(item.frame_path).name,
                "timestamp_sec": round(item.timestamp_sec, 2),
                "ocr_text": text,
                "scene_score": round(item.scene_score, 4),
                "reason": item.reason,
            }
        )

    csv_path = base_output / "frame_ocr_mapping.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["frame", "timestamp_sec", "ocr_text", "scene_score", "reason"],
        )
        writer.writeheader()
        writer.writerows(rows)

    json_path = base_output / "frame_ocr_mapping.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(rows)} keyframe OCR rows")
    print(f"CSV: {csv_path}")
    print(f"JSON: {json_path}")


if __name__ == "__main__":
    main()
