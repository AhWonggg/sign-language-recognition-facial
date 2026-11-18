"""Builds the upload bundle for the CPU-vs-GPU inference latency comparison
(notebooks/latency_gpu.ipynb). Validation clips only: no test clip, test
landmark file or test label leaves this machine (same rule as
scripts/prepare_custom10_gpu_bundle.py). Latency does not depend on labels,
so the validation clips stand in for the test clips; the laptop CPU run is
repeated on the same clips (outputs/custom10/latency_device/laptop_cpu).

Writes outputs/custom10/latency_device/upload/latency_gpu_upload.zip
(+ .sha256), laid out like the repository so scripts/benchmark_latency.py
runs unchanged from the unzipped folder:

* the first --clips + --warmup validation videos (raw .mp4, the benchmark's
  input) and the split table restricted to those clips;
* the inference code the benchmark imports (scripts/benchmark_latency.py and
  the src modules it loads);
* MediaPipe's hand and face landmarker models;
* the checkpoints of the three timed pipelines: hand-only Transformer
  (sign model), fine-tuned MobileNetV3-Small CNN, FER-2013 ResNet-18
  (facial expression) with its selection.json;
* the cached ImageNet MobileNetV3-Small weights (torch_hub/; the fine-tuned
  CNN is built from them before its own weights are loaded);
* Linux/Python 3.12 wheels of MediaPipe 0.10.35 and OpenCV 5.0.0.93
  (headless) plus pure-Python/matplotlib helpers, from
  outputs/custom10/latency_device/upload/wheels/ (pip download, see --help);
  the notebook installs them into a private folder with --no-deps, so the
  host's numpy/torch are never touched;
* bundle.json with every member's SHA-256 and the git commit;
and copies notebooks/latency_gpu.ipynb next to it.

upload/ is git-ignored (raw videos are non-redistributable).

Usage:
    python scripts/prepare_latency_gpu_bundle.py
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

import pandas as pd
import torch

from src import config, custom10

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

PROJECT_ROOT = config.PROJECT_ROOT
LATENCY_DIR = config.CUSTOM10_REPORTS_DIR / "latency_device"
UPLOAD_DIR = LATENCY_DIR / "upload"
WHEELS_DIR = UPLOAD_DIR / "wheels"
NOTEBOOK = PROJECT_ROOT / "notebooks" / "latency_gpu.ipynb"
CNN_WEIGHTS = "mobilenet_v3_small-047dcff4.pth"
REQUIRED_WHEELS = ("mediapipe-0.10.35", "opencv_contrib_python_headless-5.0.0.93")
BUNDLE_CODE = [
    "scripts/benchmark_latency.py",
    "src/__init__.py", "src/config.py", "src/custom10.py", "src/vocabulary.py", "src/inference.py", "src/sequence.py",
    "src/face_features.py", "src/hand_pose_features.py", "src/facial_affect.py", "src/facial_analysis.py",
    "src/fer_affect.py", "src/fer_labels.py",
    "src/models/__init__.py", "src/models/attention.py", "src/models/cnn_baseline.py", "src/models/face_encoder.py",
    "src/models/fusion_variants.py", "src/models/model_factory.py", "src/models/transformer_encoder.py",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clips", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()

    split = pd.read_csv(config.CUSTOM10_SPLIT_PATH, dtype={"video_id": str, "signer_id": str})
    val = split[split["split"] == "val"].head(args.clips + args.warmup)  # the clips benchmark_latency.py --split val takes
    if len(val) < args.clips + args.warmup:
        raise SystemExit(f"only {len(val)} validation clips")

    rel = lambda p: Path(p).resolve().relative_to(PROJECT_ROOT).as_posix()  # noqa: E731
    members: dict[str, Path] = {}
    for vid in val["video_id"]:
        p = custom10.video_path_for(vid)
        members[rel(p)] = p
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    split_val = UPLOAD_DIR / "custom10_split.csv"
    val.to_csv(split_val, index=False)
    members[rel(config.CUSTOM10_SPLIT_PATH)] = split_val
    for code in BUNDLE_CODE:
        members[code] = PROJECT_ROOT / code
    for p in (config.HAND_MODEL_PATH, config.MODEL_PATH):
        members[rel(p)] = p

    hand_run = config.CUSTOM10_MODELS_OUTPUT_DIR / config.CUSTOM10_DEFAULT_RUN_NAME
    for p in (hand_run / "checkpoint.pt", hand_run / "model_config.json"):
        members[rel(p)] = p
    cnn_ckpt = config.CUSTOM10_MODELS_OUTPUT_DIR / "cnn" / "mobilenet_v3_small_finetuned" / "seed42" / "checkpoint.pt"
    members[rel(cnn_ckpt)] = cnn_ckpt
    selection = json.loads(config.FACIAL_AFFECT_SELECTION_PATH.read_text(encoding="utf-8"))
    members[rel(config.FACIAL_AFFECT_SELECTION_PATH)] = config.FACIAL_AFFECT_SELECTION_PATH
    fer_ckpt = PROJECT_ROOT / selection["selected_checkpoint"]
    members[rel(fer_ckpt)] = fer_ckpt
    weights = Path(torch.hub.get_dir()) / "checkpoints" / CNN_WEIGHTS
    if not weights.exists():
        raise SystemExit(f"{weights} not found - run any CNN script once so torchvision caches it.")
    members[f"torch_hub/hub/checkpoints/{CNN_WEIGHTS}"] = weights  # TORCH_HOME=<bundle>/torch_hub

    wheels = sorted(WHEELS_DIR.glob("*.whl"))
    for need in REQUIRED_WHEELS:
        if not any(w.name.startswith(need) for w in wheels):
            raise SystemExit(f"wheel {need}* missing in {WHEELS_DIR} - see the pip download command in notebooks/latency_gpu.ipynb")
    for w in wheels:
        members[f"wheels/{w.name}"] = w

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
        "split": "val",
        "clips": args.clips,
        "warmup": args.warmup,
        "video_ids": list(val["video_id"]),
        "pipelines": ["app", "hand", "cnn_finetuned"],
        "torch_home": "torch_hub",
        "files": {name: {"sha256": sha256_file(p), "bytes": p.stat().st_size} for name, p in members.items()},
    }
    zip_path = UPLOAD_DIR / "latency_gpu_upload.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name, p in members.items():
            stored = p.suffix in (".mp4", ".whl", ".pt", ".pth", ".task")  # already compressed
            zf.write(p, name, compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED)
        zf.writestr("bundle.json", json.dumps(bundle_info, indent=2))
    split_val.unlink()
    digest = sha256_file(zip_path)
    (UPLOAD_DIR / f"{zip_path.name}.sha256").write_text(f"{digest}  {zip_path.name}\n", encoding="utf-8")
    if NOTEBOOK.exists():
        shutil.copy2(NOTEBOOK, UPLOAD_DIR / NOTEBOOK.name)
    else:
        logger.warning("%s not found - upload the notebook separately.", NOTEBOOK)
    logger.info(
        "Wrote %s (%.0f MB, %d members, %d clips, sha256 %s)%s", zip_path, zip_path.stat().st_size / 1e6, len(members), len(val), digest,
        " - WARNING: uncommitted changes, bundle.json records the commit it was built on top of" if dirty else "",
    )


if __name__ == "__main__":
    main()
