"""Image hashing and the duplicate policy for the FER-2013 pilot, shared by
scripts/audit_fer2013.py (writes the manifest) and its tests.

Duplicates are found on decoded pixels, not file bytes, so a re-encoded copy
of the same image is still caught. Policy (decision D5, 2026-10-29):

* test is never changed. A test image's copies in val or train are dropped
  ("duplicate_of_test"); a val image's copies in train are dropped
  ("duplicate_of_val").
* Copies within train (or within val): if they all carry the same class, the
  first by path is kept and the rest dropped ("duplicate_within_split"); if
  their classes disagree, all of them are dropped ("conflicting_duplicate").
* Copies within test are only reported.

Excluded-class images (Fear, Disgust) still take part in matching: a train
Happy image identical to a test Fear image is a copy of a test image.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from PIL import Image

SPLIT_PRIORITY = {"test": 0, "val": 1, "train": 2}
EXPECTED_SIZE = (48, 48)


def pixel_sha256(pixels: np.ndarray) -> str:
    """SHA-256 of a uint8 greyscale image's shape and pixel bytes."""
    pixels = np.ascontiguousarray(pixels, dtype=np.uint8)
    digest = hashlib.sha256(f"{pixels.shape[0]}x{pixels.shape[1]}:".encode())
    digest.update(pixels.tobytes())
    return digest.hexdigest()


def dhash(pixels: np.ndarray) -> str:
    """64-bit difference hash: equal for near-identical images (small shifts,
    re-compression). Used for a report only, never to drop images."""
    small = np.asarray(Image.fromarray(pixels).resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def load_greyscale(path) -> tuple[np.ndarray, str]:
    """(uint8 HxW pixels, original PIL mode). Raises on unreadable files."""
    with Image.open(path) as im:
        im.load()
        mode = im.mode
        pixels = np.asarray(im.convert("L"), dtype=np.uint8)
    return pixels, mode


def apply_duplicate_policy(df: pd.DataFrame) -> pd.DataFrame:
    """Fill `dup_group` (-1 = unique) and, for rows with no reason yet,
    `excluded_reason` per the policy above. Needs columns relpath, split,
    source_class, sha256, excluded_reason ("" = kept so far)."""
    out = df.copy()
    out["dup_group"] = -1
    hashed = out[out["sha256"] != ""]
    counts = hashed["sha256"].value_counts()
    shared = counts[counts > 1].index
    for group_id, sha in enumerate(sorted(shared)):
        rows = out.index[out["sha256"] == sha]
        out.loc[rows, "dup_group"] = group_id
        group = out.loc[rows]
        top = min(group["split"], key=SPLIT_PRIORITY.__getitem__)
        drop: dict[int, str] = {i: f"duplicate_of_{top}" for i in group.index[group["split"] != top]}
        same_split = group[group["split"] == top].sort_values("relpath")
        if len(same_split) > 1 and top != "test":
            if same_split["source_class"].nunique() > 1:
                drop.update({i: "conflicting_duplicate" for i in same_split.index})
            else:
                drop.update({i: "duplicate_within_split" for i in same_split.index[1:]})
        for i, reason in drop.items():
            if out.at[i, "excluded_reason"] == "":
                out.at[i, "excluded_reason"] = reason
    return out
