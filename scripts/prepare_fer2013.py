"""F3 of the FER-2013 affect pilot: image arrays, a face-detection sample
and the GPU upload bundle. Run scripts/audit_fer2013.py first.

Reads the kept rows of outputs/fer2013/manifest.csv (excluded_reason ""),
re-checks each image's pixel hash against the manifest, and writes:
* outputs/fer2013/data/fer5_48_trainval.npz - train + val (goes to the GPU host)
* outputs/fer2013/data/fer5_48_test.npz     - test (stays on this machine)
  arrays: images (N,48,48) uint8, labels, splits, relpaths, sha256, label_names
* outputs/fer2013/face_detection_sample.{csv,json} - MediaPipe FaceLandmarker
  on a stratified train sample, at native 48x48 and upscaled 4x. Measures
  whether the landmark route of docs/facial_tasks_feasibility.md §5 is even
  possible on FER-2013; nothing is re-cropped.
* outputs/fer2013/upload/fer2013_upload.zip (+ .sha256) - trainval npz, its
  manifest rows, the training code, the cached ImageNet ResNet-18 weights
  (if found), bundle.json with every member's SHA-256; plus a copy of
  notebooks/fer2013_gpu.ipynb next to it.

data/ and upload/ are git-ignored (they are copies of the third-party images).

Usage:
    FER2013_ROOT="<path to FER-2013 Dataset>" python scripts/prepare_fer2013.py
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

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src import config, fer2013_data, fer_labels

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = config.PROJECT_ROOT
BUNDLE_CODE = ["src/__init__.py", "src/fer_labels.py", "src/fer_affect.py", "scripts/train_fer2013.py"]
NOTEBOOK = PROJECT_ROOT / "notebooks" / "fer2013_gpu.ipynb"
RESNET18_WEIGHTS = "resnet18-f37072fd.pth"
DETECTION_UPSCALE = 4


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_kept(manifest: pd.DataFrame, root: Path) -> dict[str, np.ndarray]:
    kept = manifest[manifest["excluded_reason"] == ""].reset_index(drop=True)
    images = np.empty((len(kept), fer2013_data.EXPECTED_SIZE[1], fer2013_data.EXPECTED_SIZE[0]), dtype=np.uint8)
    for i, row in enumerate(tqdm(kept.itertuples(), total=len(kept), desc="Loading kept images")):
        pixels, _ = fer2013_data.load_greyscale(root / row.relpath)
        if fer2013_data.pixel_sha256(pixels) != row.sha256:
            raise SystemExit(f"{row.relpath}: pixels changed since the audit - rerun scripts/audit_fer2013.py")
        images[i] = pixels
    return {
        "images": images,
        "labels": kept["label_id"].to_numpy(np.int64),
        "splits": kept["split"].to_numpy(dtype="U5"),
        "relpaths": kept["relpath"].to_numpy(dtype="U64"),
        "sha256": kept["sha256"].to_numpy(dtype="U64"),
        "label_names": np.array(fer_labels.AFFECT_LABELS, dtype="U16"),
    }


def save_split_files(arrays: dict[str, np.ndarray], data_dir: Path) -> tuple[Path, Path]:
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, splits in (("trainval", ("train", "val")), ("test", ("test",))):
        mask = np.isin(arrays["splits"], splits)
        path = data_dir / f"fer5_48_{name}.npz"
        np.savez_compressed(path, **{k: (v if k == "label_names" else v[mask]) for k, v in arrays.items()})
        logger.info("Wrote %s (%d images, %.1f MB)", path, int(mask.sum()), path.stat().st_size / 1e6)
        paths.append(path)
    return paths[0], paths[1]


def face_detection_sample(arrays: dict[str, np.ndarray], per_class: int, seed: int, out_dir: Path) -> dict:
    from src.face_features import FaceLandmarkerModel

    rng = np.random.default_rng(seed)
    train = np.flatnonzero(arrays["splits"] == "train")
    picks = np.concatenate([
        rng.choice(train[arrays["labels"][train] == c], per_class, replace=False) for c in range(fer_labels.NUM_CLASSES)
    ])
    rows = []
    with FaceLandmarkerModel(running_mode="IMAGE") as detector:
        for i in tqdm(picks, desc="Face detection sample"):
            rgb = cv2.cvtColor(arrays["images"][i], cv2.COLOR_GRAY2RGB)
            big = cv2.resize(rgb, None, fx=DETECTION_UPSCALE, fy=DETECTION_UPSCALE, interpolation=cv2.INTER_CUBIC)
            rows.append({
                "relpath": arrays["relpaths"][i],
                "label": fer_labels.AFFECT_LABELS[arrays["labels"][i]],
                "detected_48": bool(detector.detect(rgb).face_landmarks),
                f"detected_{48 * DETECTION_UPSCALE}": bool(detector.detect(big).face_landmarks),
            })
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "face_detection_sample.csv", index=False)
    rate_cols = [c for c in df.columns if c.startswith("detected_")]
    summary = {
        "detector": "MediaPipe FaceLandmarker (IMAGE mode, models/face_landmarker.task)",
        "sample": f"{per_class} train images per class, seed {seed}",
        "n": len(df),
        "detection_rate": {c: float(df[c].mean()) for c in rate_cols},
        "detection_rate_by_label": {c: df.groupby("label")[c].mean().round(4).to_dict() for c in rate_cols},
        "purpose": "Measurement only - FER-2013 images are used as already face-cropped; nothing is re-cropped.",
    }
    (out_dir / "face_detection_sample.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Face detection rate: %s", summary["detection_rate"])
    return summary


def git_state() -> tuple[str, bool]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip())
        return commit, dirty
    except Exception:
        return "unknown", True


def build_bundle(trainval_path: Path, manifest: pd.DataFrame, upload_dir: Path, include_weights: bool) -> Path:
    upload_dir.mkdir(parents=True, exist_ok=True)
    members: dict[str, Path] = {f"data/{trainval_path.name}": trainval_path}
    trainval_manifest = upload_dir / "manifest_trainval.csv"
    kept = manifest[(manifest["excluded_reason"] == "") & manifest["split"].isin(["train", "val"])]
    kept[["relpath", "split", "label", "label_id", "sha256"]].to_csv(trainval_manifest, index=False)
    members["data/manifest_trainval.csv"] = trainval_manifest
    for rel in BUNDLE_CODE:
        members[rel] = PROJECT_ROOT / rel
    weights = Path(torch.hub.get_dir()) / "checkpoints" / RESNET18_WEIGHTS
    if include_weights:
        if weights.exists():
            members[f"data/{RESNET18_WEIGHTS}"] = weights
        else:
            logger.warning("%s not in the torch hub cache - the GPU host will have to download it.", RESNET18_WEIGHTS)

    commit, dirty = git_state()
    bundle_info = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": commit,
        "git_dirty": dirty,
        "counts": kept["split"].value_counts().to_dict(),
        "label_names": list(fer_labels.AFFECT_LABELS),
        "files": {name: {"sha256": sha256_file(path), "bytes": path.stat().st_size} for name, path in members.items()},
    }
    zip_path = upload_dir / "fer2013_upload.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, path in members.items():
            # npz is already compressed and .pth barely compresses - store them.
            zf.write(path, name, compress_type=zipfile.ZIP_STORED if path.suffix in (".npz", ".pth") else zipfile.ZIP_DEFLATED)
        zf.writestr("bundle.json", json.dumps(bundle_info, indent=2))
    trainval_manifest.unlink()
    digest = sha256_file(zip_path)
    (upload_dir / "fer2013_upload.zip.sha256").write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    if NOTEBOOK.exists():
        shutil.copy2(NOTEBOOK, upload_dir / NOTEBOOK.name)
    else:
        logger.warning("%s not found - upload the notebook separately.", NOTEBOOK)
    logger.info("Wrote %s (%.1f MB, sha256 %s)%s", zip_path, zip_path.stat().st_size / 1e6, digest, " - WARNING: uncommitted changes" if dirty else "")
    return zip_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=config.FER2013_ROOT)
    parser.add_argument("--manifest", type=Path, default=config.FER2013_MANIFEST_PATH)
    parser.add_argument("--detection-per-class", type=int, default=100, help="0 skips the face-detection sample")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-weights", action="store_true", help="leave the ImageNet ResNet-18 weights out of the bundle")
    args = parser.parse_args()
    if not args.manifest.exists():
        raise SystemExit(f"{args.manifest} not found - run scripts/audit_fer2013.py first.")
    manifest = pd.read_csv(args.manifest, keep_default_na=False, dtype={"sha256": str})

    arrays = load_kept(manifest, args.root)
    trainval_path, _ = save_split_files(arrays, config.FER2013_DATA_DIR)
    if args.detection_per_class > 0:
        face_detection_sample(arrays, args.detection_per_class, args.seed, config.FER2013_OUTPUT_DIR)
    build_bundle(trainval_path, manifest, config.FER2013_UPLOAD_DIR, include_weights=not args.no_weights)


if __name__ == "__main__":
    main()
