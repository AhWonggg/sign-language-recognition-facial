"""Builds the GPU upload bundle for the fine-tuned-CNN comparison
(docs/cnn_finetune_protocol.md). Train and validation data only: no test
clip, test landmark file or test label leaves this machine.

1. Decodes every train/val clip with the CPU inference code
   (cnn_baseline.read_sampled_frames + resize_frames_uint8) into
   outputs/custom10/cnn_finetune/data/frames_trainval.npy (N, 32, 224, 224, 3)
   uint8 + frames_trainval.json (ids, labels, signers, decoded frame counts,
   SHA-256). Skipped if it already exists for the same clips.
2. Writes outputs/custom10/cnn_finetune/upload/custom10_gpu_upload.zip
   (+ .sha256), laid out like the repository so the scripts run unchanged
   from the unzipped folder:
   * the frames file, the train/val landmark tensors, masks and labels
     (for the Transformer GPU runs), the split table restricted to
     train/val, the label map and sequence-length stats;
   * the training code (train_custom10_cnn_finetune.py, train_custom10.py,
     run_custom10_grid.py and the src modules they import);
   * the cached ImageNet MobileNetV3-Small weights;
   * bundle.json with every member's SHA-256 and the git commit;
   and copies notebooks/custom10_gpu.ipynb next to it.

data/ and upload/ are git-ignored (derived from the non-redistributable videos).

Usage:
    python scripts/prepare_custom10_gpu_bundle.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src import config, custom10, vocabulary
from src.models import cnn_baseline

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = config.PROJECT_ROOT
FINETUNE_DIR = config.CUSTOM10_REPORTS_DIR / "cnn_finetune"
FRAMES_PATH = FINETUNE_DIR / "data" / "frames_trainval.npy"
UPLOAD_DIR = FINETUNE_DIR / "upload"
NOTEBOOK = PROJECT_ROOT / "notebooks" / "custom10_gpu.ipynb"
WEIGHTS_NAME = "mobilenet_v3_small-047dcff4.pth"
BUNDLE_WEIGHTS = f"models/{WEIGHTS_NAME}"
BUNDLE_CODE = [
    "src/__init__.py", "src/config.py", "src/vocabulary.py", "src/train.py", "src/dataset.py", "src/tuning.py",
    "src/models/__init__.py", "src/models/attention.py", "src/models/cnn_baseline.py", "src/models/face_encoder.py",
    "src/models/fusion_variants.py", "src/models/model_factory.py", "src/models/transformer_encoder.py",
    "src/preprocessing/__init__.py", "src/preprocessing/landmark_augmentation.py",
    "scripts/train_custom10_cnn_finetune.py", "scripts/train_custom10.py", "scripts/run_custom10_grid.py",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state() -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip())
        return commit, dirty
    except Exception:
        return "unknown", True


def build_frames(rows: pd.DataFrame, rebuild: bool) -> dict:
    meta_path = FRAMES_PATH.with_suffix(".json")
    if FRAMES_PATH.exists() and meta_path.exists() and not rebuild:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["video_ids"] == list(rows["video_id"]) and meta.get("sha256") == sha256_file(FRAMES_PATH):
            logger.info("Reusing %s (%d clips)", FRAMES_PATH, len(rows))
            return meta
        logger.info("%s is stale - rebuilding", FRAMES_PATH)
    FRAMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    shape = (len(rows), cnn_baseline.NUM_FRAMES, cnn_baseline.IMAGE_SIZE, cnn_baseline.IMAGE_SIZE, 3)
    frames = np.lib.format.open_memmap(FRAMES_PATH, mode="w+", dtype=np.uint8, shape=shape)
    decoded = []
    for i, vid in enumerate(tqdm(rows["video_id"], desc="Decoding train/val clips")):
        sampled, n = cnn_baseline.read_sampled_frames(custom10.video_path_for(vid))
        frames[i] = cnn_baseline.resize_frames_uint8(sampled)
        decoded.append(n)
    frames.flush()
    del frames
    meta = {
        "video_ids": list(rows["video_id"]),
        "class_ids": [int(c) for c in rows["class_id"]],
        "splits": list(rows["split"]),
        "signer_ids": list(rows["signer_id"]),
        "decoded_frames": decoded,
        "label_names": [vocabulary.ID_TO_LABEL[str(i)] for i in range(len(vocabulary.ID_TO_LABEL))],
        "num_frames": cnn_baseline.NUM_FRAMES,
        "image_size": cnn_baseline.IMAGE_SIZE,
        "preprocessing": "src/models/cnn_baseline.py read_sampled_frames + resize_frames_uint8 (RGB uint8, before ImageNet normalisation)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sha256": sha256_file(FRAMES_PATH),
    }
    meta_path.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    logger.info("Wrote %s (%.2f GB)", FRAMES_PATH, FRAMES_PATH.stat().st_size / 1e9)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rebuild-frames", action="store_true")
    args = parser.parse_args()

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str, "signer_id": str})
    rows = split[split["split"].isin(["train", "val"])].reset_index(drop=True)
    meta = build_frames(rows, args.rebuild_frames)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    split_trainval = UPLOAD_DIR / "custom10_split.csv"
    rows.to_csv(split_trainval, index=False)
    rel = lambda p: p.relative_to(PROJECT_ROOT).as_posix()  # noqa: E731
    members: dict[str, Path] = {rel(p): p for p in (FRAMES_PATH, FRAMES_PATH.with_suffix(".json"))}
    members[rel(config.CUSTOM10_SPLIT_PATH)] = split_trainval
    for p in (config.CUSTOM10_ID_TO_LABEL_PATH, config.CUSTOM10_SEQUENCE_STATS_PATH):
        members[rel(p)] = p
    for vid in rows["video_id"]:
        for directory, suffix in (
            (config.CUSTOM10_RAW_FACE_HAND_POSE_DIR, ".npy"), (config.CUSTOM10_MASKS_DIR, ".npy"), (config.CUSTOM10_LABELS_DIR, ".json"),
        ):
            p = directory / f"{vid}{suffix}"
            members[rel(p)] = p
    for code in BUNDLE_CODE:
        members[code] = PROJECT_ROOT / code
    weights = Path(torch.hub.get_dir()) / "checkpoints" / WEIGHTS_NAME
    if not weights.exists():
        raise SystemExit(f"{weights} not found - run any frozen-CNN script once so torchvision caches it.")
    members[BUNDLE_WEIGHTS] = weights
    missing = [name for name, p in members.items() if not p.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} bundle members missing, e.g. {missing[:3]}")
    test_ids = set(split.loc[split["split"] == "test", "video_id"])
    leaked = [name for name in members if Path(name).stem in test_ids]
    if leaked:
        raise SystemExit(f"test clips would be uploaded: {leaked[:3]}")

    commit, dirty = git_state()
    bundle_info = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "counts": rows["split"].value_counts().to_dict(),
        "frames_sha256": meta["sha256"],
        "backbone_weights": BUNDLE_WEIGHTS,
        "files": {name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for name, p in tqdm(members.items(), desc="Hashing")},
    }
    zip_path = UPLOAD_DIR / "custom10_gpu_upload.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, p in tqdm(members.items(), desc="Zipping"):
            zf.write(p, name, compress_type=zipfile.ZIP_STORED if p.suffix == ".pth" else zipfile.ZIP_DEFLATED)
        zf.writestr("bundle.json", json.dumps(bundle_info, indent=2))
    split_trainval.unlink()
    digest = sha256_file(zip_path)
    (UPLOAD_DIR / f"{zip_path.name}.sha256").write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    if NOTEBOOK.exists():
        shutil.copy2(NOTEBOOK, UPLOAD_DIR / NOTEBOOK.name)
    else:
        logger.warning("%s not found - upload the notebook separately.", NOTEBOOK)
    logger.info(
        "Wrote %s (%.0f MB, %d members, sha256 %s)%s", zip_path, zip_path.stat().st_size / 1e6, len(members), digest,
        " - WARNING: uncommitted changes, bundle.json records the commit it was built on top of" if dirty else "",
    )


if __name__ == "__main__":
    main()
