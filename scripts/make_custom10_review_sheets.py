"""Writes one contact sheet per target word (a row of evenly spaced frames per
clip, labelled with source / gloss / variant / included-or-excluded) so a
person who knows ASL can confirm that every clip mapped to a word really
shows the same sign.

The variant decisions in src/vocabulary.py were made from sheets like these.
Output goes to dataset/processed/custom10/review/, which is git-ignored: the
frames come from WLASL and ASL Citizen video and must not be redistributed.

Usage:
    python scripts/make_custom10_review_sheets.py                 # every word, up to 8 clips per source
    python scripts/make_custom10_review_sheets.py --word what --per-source 40
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, custom10, vocabulary

REVIEW_DIR = config.CUSTOM10_PROCESSED_DIR / "review"
TILE_H, TILE_W, FRAMES_PER_CLIP = 160, 215, 6


def clip_strip(path: Path, label: str, color: tuple[int, int, int]) -> np.ndarray | None:
    capture = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        return None
    tiles = []
    for i in np.linspace(len(frames) * 0.15, len(frames) * 0.85, FRAMES_PER_CLIP).astype(int):
        frame = frames[min(i, len(frames) - 1)]
        scale = TILE_H / frame.shape[0]
        frame = cv2.resize(frame, (max(int(frame.shape[1] * scale), 1), TILE_H))
        tile = np.zeros((TILE_H, TILE_W, 3), np.uint8)
        width = min(TILE_W, frame.shape[1])
        offset = (frame.shape[1] - width) // 2
        tile[:, :width] = frame[:, offset : offset + width]
        tiles.append(tile)
    strip = np.hstack(tiles)
    cv2.putText(strip, label, (5, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return strip


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--word", choices=vocabulary.TARGET_WORDS)
    parser.add_argument("--per-source", type=int, default=8)
    args = parser.parse_args()

    samples = custom10.load_samples()
    manifest_word = samples["gloss"].where(samples["included"], samples["source_gloss"].str.lower().str.rstrip("0123456789"))
    REVIEW_DIR.mkdir(parents=True, exist_ok=True)

    for word in [args.word] if args.word else vocabulary.TARGET_WORDS:
        rows = samples[manifest_word == word]
        strips = []
        for _source, group in rows.groupby("source"):
            # Excluded clips first, so a disputed variant is always on the sheet.
            for row in group.sort_values("included").head(args.per_source).to_dict("records"):
                state = "included" if row["included"] else "EXCLUDED"
                label = f"{row['source']} {row['source_gloss']}/{row['source_variant']} {state} {row['video_id'][-22:]}"
                strip = clip_strip(custom10.video_path_for(row["video_id"]), label, (0, 255, 255) if row["included"] else (0, 0, 255))
                if strip is not None:
                    strips.append(strip)
        if strips:
            out = REVIEW_DIR / f"review_{word}.jpg"
            cv2.imwrite(str(out), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 75])
            print(f"{word}: {len(strips)} clips -> {out}")


if __name__ == "__main__":
    main()
