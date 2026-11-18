"""PyTorch Dataset for the padded custom10 training tensors built by
src/preprocessing/build_custom10_multimodal_features.py.

Reads dataset/metadata/custom10_split.csv to decide which video_ids belong to
a given split, then loads the corresponding padded (target_length, 1598)
feature/mask arrays and label from dataset/processed/custom10/
{raw_face_hand_pose,masks,labels}. Rows with any other split value are never
selectable through this class.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from src import config

VALID_SPLITS = ("train", "val", "test")


class MultimodalSignDataset(Dataset):
    """One sample = one video's padded (target_length, 1598) feature tensor,
    its (target_length,) padding mask, and its gloss class_id label."""

    def __init__(
        self,
        split: str,
        split_csv: Path = config.CUSTOM10_SPLIT_PATH,
        features_dir: Path = config.CUSTOM10_RAW_FACE_HAND_POSE_DIR,
        masks_dir: Path = config.CUSTOM10_MASKS_DIR,
        labels_dir: Path = config.CUSTOM10_LABELS_DIR,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")

        self.split = split
        self.split_csv = Path(split_csv)
        self.features_dir = Path(features_dir)
        self.masks_dir = Path(masks_dir)
        self.labels_dir = Path(labels_dir)

        split_df = pd.read_csv(
            split_csv,
            dtype={"video_id": str, "gloss": str, "class_id": int, "signer_id": str, "split": str},
        )
        self.rows = split_df.loc[split_df["split"] == split].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def _path_for(self, directory: Path, video_id: str, suffix: str) -> Path:
        path = directory / f"{video_id}{suffix}"
        if not path.exists():
            raise FileNotFoundError(
                f"{self.split} split references video_id={video_id!r} in "
                f"{self.split_csv}, but {path} is missing. "
                "Run `python -m src.preprocessing.build_custom10_multimodal_features` first."
            )
        return path

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | str]:
        row = self.rows.iloc[idx]
        video_id = row["video_id"]

        feature_path = self._path_for(self.features_dir, video_id, ".npy")
        mask_path = self._path_for(self.masks_dir, video_id, ".npy")
        label_path = self._path_for(self.labels_dir, video_id, ".json")

        features = np.load(feature_path)
        mask = np.load(mask_path)
        label = json.loads(label_path.read_text(encoding="utf-8"))

        return {
            "features": torch.from_numpy(features).float(),
            "mask": torch.from_numpy(mask).bool(),
            "label": torch.tensor(label["class_id"], dtype=torch.long),
            "video_id": video_id,
        }
