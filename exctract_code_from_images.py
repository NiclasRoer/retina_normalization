import argparse
import importlib
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

IMAGE_SUFFIX = {".png"}
VIDEO_SUFFIX = {".mp4"}


def reconstruct_lines(results: list) -> str:
    """Order OCR boxes and approximate spaces from their positions in the image."""
    if not results:
        return ""

    boxes = sorted(
        ((min(point[0] for point in box), min(point[1] for point in box), text, box) for box, text, _ in results),
        key=lambda item: (item[1], item[0]),
    )
    char_widths = [
        (max(point[0] for point in box) - left) / len(text)
        for left, _, text, box in boxes
        if text
    ]
    char_width = sorted(char_widths)[len(char_widths) // 2] if char_widths else 8
    left_margin = min(left for left, _, _, _ in boxes)
    rows: list[list[tuple[float, str, float]]] = []
    row_tops: list[float] = []
    for left, top, text, box in boxes:
        height = max(point[1] for point in box) - top
        if rows and abs(top - row_tops[-1]) <= height / 2:
            rows[-1].append((left, text, max(point[0] for point in box)))
        else:
            rows.append([(left, text, max(point[0] for point in box))])
            row_tops.append(top)

        lines = []
        for row in rows:
            cursor = left_margin
            parts = []
            for left, text, right in sorted(row):
                parts.append(" " * max(0, round((left, cursor) / char_width)))
                parts.append(text)
                cursor = right
            lines.append("".join(parts))
        return "\n".join(lines) + "\n"


def extract_code(image_path: Path, ocr: object) -> str:
    """Apply OCR to a screebshot after correcting its EXIF orientation."""
    with Image.open(image_path) as image:
        pixels = np.asarray(ImageOps.exif_transpose(image).convert('RGB'))
    results, _ = ocr(pixels)
    return reconstruct_lines(results)


def extract_video(video_path: Path, ocr: object, interval: float) -> str:
    """Sample video frames and retain only changes in recognized code."""
    pass


def main() -> None:
    """Extract text from an image, a video, or media directly inside a folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="An image, video or directory of media.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for extracted .txt files.")
    parser.add_argument("--interval", type=float, default=2.0, help="Seconds between sampled video frames (default: 2).")
    args = parser.parse_args()
    if not np.isfinite(args.interval) or args.interval <= 0:
        parser.error("--interval must be a positive, finite number.")

    suffixes = IMAGE_SUFFIX | VIDEO_SUFFIX
    if args.input.is_file() and args.input.suffix.lower() in suffixes:
        media = [args.input]
    elif args.input.is_dir():
        media = sorted(path for path in args.input.iterdir() if path.is_file() and path.suffix.lower() in suffixes)
    else:
        parser.error("input must be a supported image, video or directory.")
    if not media:
        parser.error("no supported images or videos found.")

    destinations = [args.output / f"{item.stem}.txt" for item in media]
    if len(set(destinations)) != len(destinations) or any(path.exists() for path in destinations):
        parser.error("output filenames collide or already exist: choose another output directory.")

    ocr = importlib.import_module("rapidocr_onnxruntime").RapidOCR()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args.output.mkdir(parents=True, exist_ok=True)
    for item, destination in zip(media, destinations, strict=True):
        text = extract_code(item, ocr) if item.suffix.lower() in IMAGE_SUFFIX else extract_video(item, ocr, args.interval)
        destination.write_text(text, encoding="utf-8")
        logging.info("%s -> %s", item, destination)


if __name__ == "__main__":
    main()