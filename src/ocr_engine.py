from __future__ import annotations

from pathlib import Path

import cv2
import pytesseract


def preprocess_for_ocr(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    binary = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )
    return binary


def run_ocr(image_path: str, lang: str = "eng+chi_sim") -> str:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Unable to decode image: {image_path}")

    processed = preprocess_for_ocr(image)
    text = pytesseract.image_to_string(processed, lang=lang)
    return " ".join(text.split())
