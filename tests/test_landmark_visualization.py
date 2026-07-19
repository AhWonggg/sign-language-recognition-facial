"""Milestone 2, Phase 4: verify landmark visualization produces viewable
image files for one How2Sign clip.

Run directly for a printed summary:
    python tests/test_landmark_visualization.py
    python tests/test_landmark_visualization.py path/to/clip.mp4

Or run under pytest:
    pytest tests/test_landmark_visualization.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.preprocessing.visualize_landmarks import visualize_video
from tests.test_face_landmarker import _default_sample_video


def run_visualization_test(video_path: Path, output_dir: Path, num_frames: int = 3) -> None:
    print(f"Video: {video_path.name}")

    # Writes into an isolated tmp_path directory, never
    # config.LANDMARK_VISUALIZATION_DIR - a test must never add files into
    # production output directories (Milestone 3 audit, Finding 6).
    saved_paths = visualize_video(video_path, output_dir=output_dir, num_frames=num_frames)

    print(f"Frames visualized: {len(saved_paths)}")
    print(f"Saved: {output_dir / video_path.stem}")

    assert len(saved_paths) > 0, "No visualization frames were saved"
    for path in saved_paths:
        assert path.exists(), f"Expected image not found: {path}"
        assert path.stat().st_size > 0, f"Image file is empty: {path}"
        assert path.suffix == ".png"

    print("Phase 4 test passed")


def test_landmark_visualization(tmp_path) -> None:
    run_visualization_test(_default_sample_video(), output_dir=tmp_path)


def main() -> None:
    import tempfile

    video_path = Path(sys.argv[1]) if len(sys.argv) > 1 else _default_sample_video()
    with tempfile.TemporaryDirectory() as tmp:
        run_visualization_test(video_path, output_dir=Path(tmp))


if __name__ == "__main__":
    main()
