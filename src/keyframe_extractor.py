from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Optional

import cv2
from tqdm import tqdm


@dataclass
class KeyframeRecord:
    frame_index: int
    timestamp_sec: float
    frame_path: str
    scene_score: float
    reason: str


def _hist_diff_score(prev_frame, curr_frame) -> float:
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

    prev_hist = cv2.calcHist([prev_gray], [0], None, [64], [0, 256])
    curr_hist = cv2.calcHist([curr_gray], [0], None, [64], [0, 256])

    cv2.normalize(prev_hist, prev_hist)
    cv2.normalize(curr_hist, curr_hist)

    return float(cv2.compareHist(prev_hist, curr_hist, cv2.HISTCMP_BHATTACHARYYA))


def extract_keyframes(
    video_path: str,
    output_dir: str,
    sample_every_sec: float = 2.0,
    scene_threshold: float = 0.35,
    max_frames: Optional[int] = None,
    show_progress: bool = True,
) -> List[KeyframeRecord]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        total_frames = None

    sample_interval_frames = max(1, int(fps * sample_every_sec))

    keyframes: List[KeyframeRecord] = []
    prev_sampled_frame = None

    frame_index = 0
    saved_count = 0

    pbar = tqdm(
        total=total_frames,
        desc="Extracting keyframes",
        unit="frame",
        disable=not show_progress,
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if frame_index % sample_interval_frames != 0:
                frame_index += 1
                pbar.update(1)
                continue

            scene_score = 1.0
            reason = "first_sample"
            should_save = prev_sampled_frame is None

            if prev_sampled_frame is not None:
                scene_score = _hist_diff_score(prev_sampled_frame, frame)
                should_save = scene_score >= scene_threshold
                reason = "scene_change" if should_save else "skip_low_change"

            if should_save:
                timestamp_sec = frame_index / fps
                frame_name = f"frame_{saved_count:05d}_{timestamp_sec:08.2f}s.jpg"
                frame_path = output / frame_name
                cv2.imwrite(str(frame_path), frame)

                keyframes.append(
                    KeyframeRecord(
                        frame_index=frame_index,
                        timestamp_sec=timestamp_sec,
                        frame_path=str(frame_path),
                        scene_score=scene_score,
                        reason=reason,
                    )
                )
                saved_count += 1
                pbar.set_postfix(saved=saved_count)

                if max_frames is not None and saved_count >= max_frames:
                    pbar.update(1)
                    break

            prev_sampled_frame = frame
            frame_index += 1
            pbar.update(1)
    finally:
        pbar.close()
        cap.release()

    return keyframes


def records_to_dict(records: List[KeyframeRecord]) -> List[dict]:
    return [asdict(r) for r in records]
