"""Extracts only the required How2Sign RGB-front videos from a large ZIP
archive, without extracting (or fully indexing into memory) the whole thing.

Input:  data/metadata/selected_video_clips.csv (needs a VIDEO_ID column)
        a How2Sign raw-video ZIP archive (path given on the CLI)
Output: data/raw/videos/<video_id>-<n>-rgb_front.mp4  (matched files only)
        reports/preprocessing/extraction_report.csv

Usage:
    python -m src.preprocessing.extract_selected_from_zip --zip "D:\\School\\Capstone\\train_raw_videos.zip"
    python -m src.preprocessing.extract_selected_from_zip --zip "..." --verify-only

Known archive quirk (see module-level NOTE below): How2Sign's raw-video
zips are commonly distributed as multi-volume split archives. If you only
downloaded/kept the last volume, its central directory still lists every
file (that's always stored in the last volume), but most files' actual
bytes live in the missing earlier volumes. This script tells those two
failure modes apart instead of silently producing corrupt files:
  - FOUND=False           -> no matching entry in the archive's index at all
  - FOUND=True, no path   -> entry is indexed but its data isn't recoverable
                              from this file (see the NOTE column)
  - FOUND=True, with path -> actually extracted and verified on disk
"""

from __future__ import annotations

import argparse
import logging
import re
import struct
import zipfile
import zlib
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CSV = config.DATA_METADATA_DIR / "selected_video_clips.csv"
DEFAULT_OUTPUT_DIR = config.DATA_RAW_VIDEOS_DIR
DEFAULT_REPORT = config.PREPROCESSING_REPORTS_DIR / "extraction_report.csv"

# How2Sign raw-video filenames look like "<VIDEO_ID>-<view_id>-rgb_front.mp4"
# inside the archive (e.g. "1TlNisOTK9Q-5-rgb_front.mp4"); this pulls the
# VIDEO_ID back out of a matching archive entry's basename.
_RGB_FRONT_PATTERN = re.compile(r"^(?P<video_id>.+)-\d+-rgb_front\.mp4$")
_LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"
# signature, version, flags, method, mtime, mdate, crc32, csize, usize, fname_len, extra_len
_LOCAL_HEADER_STRUCT = struct.Struct("<4s5H3I2H")

REPORT_COLUMNS = ["VIDEO_ID", "FOUND", "EXTRACTED_PATH", "NOTE"]


def _patch_zipfile_disk_spanning() -> None:
    """Neutralizes zipfile's "zipfiles that span multiple disks are not
    supported" guard.

    NOTE: this only lets Python *open* an archive whose ZIP64 end-of-
    central-directory locator has a stale multi-disk marker (e.g. it was
    originally split into volumes and later concatenated back together).
    It does NOT fix missing/incorrect local-header offsets caused by an
    actually-incomplete volume set — that's what _has_valid_local_header()
    below is for.
    """
    def _patched(fpin, offset, endrec):
        fpin.seek(offset - zipfile.sizeEndCentDir64Locator, 2)
        data = fpin.read(zipfile.sizeEndCentDir64Locator)
        if len(data) != zipfile.sizeEndCentDir64Locator:
            return endrec
        sig, _diskno, _reloff, _disks = struct.unpack(zipfile.structEndArchive64Locator, data)
        if sig != zipfile.stringEndArchive64Locator:
            return endrec

        fpin.seek(offset - zipfile.sizeEndCentDir64Locator - zipfile.sizeEndCentDir64, 2)
        data = fpin.read(zipfile.sizeEndCentDir64)
        if len(data) != zipfile.sizeEndCentDir64:
            return endrec
        sig, _sz, _cv, _rv, disk_num, disk_dir, dircount, dircount2, dirsize, diroffset = struct.unpack(
            zipfile.structEndArchive64, data
        )
        if sig != zipfile.stringEndArchive64:
            return endrec

        endrec[zipfile._ECD_SIGNATURE] = sig
        endrec[zipfile._ECD_DISK_NUMBER] = disk_num
        endrec[zipfile._ECD_DISK_START] = disk_dir
        endrec[zipfile._ECD_ENTRIES_THIS_DISK] = dircount
        endrec[zipfile._ECD_ENTRIES_TOTAL] = dircount2
        endrec[zipfile._ECD_SIZE] = dirsize
        endrec[zipfile._ECD_OFFSET] = diroffset
        return endrec

    zipfile._EndRecData64 = _patched


def load_video_ids(csv_path: Path | str) -> list[str]:
    """Reads the unique VIDEO_ID values from the selected-clips CSV,
    preserving first-seen order."""
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Selected-clips file not found: {csv_path}\n"
            "Run `python -m src.preprocessing.extract_video_clips` first."
        )
    df = pd.read_csv(csv_path)
    if "VIDEO_ID" not in df.columns:
        raise ValueError(f"'VIDEO_ID' column not found. Columns present: {list(df.columns)}")
    video_ids = pd.unique(df["VIDEO_ID"].dropna().astype(str)).tolist()
    logger.info("Loaded %d unique VIDEO_ID values from %s", len(video_ids), csv_path)
    return video_ids


def open_archive(zip_path: Path | str) -> zipfile.ZipFile:
    zip_path = Path(zip_path)
    if not zip_path.exists():
        raise FileNotFoundError(f"ZIP archive not found: {zip_path}")
    _patch_zipfile_disk_spanning()
    return zipfile.ZipFile(zip_path)


def build_rgb_front_index(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    """Indexes only *-rgb_front.mp4 entries by VIDEO_ID, ignoring every
    other file in the archive (satisfies "do not extract unrelated
    files" without ever touching non-matching entries)."""
    index: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        match = _RGB_FRONT_PATTERN.match(Path(info.filename).name)
        if not match:
            continue
        video_id = match.group("video_id")
        if video_id in index:
            logger.warning("Duplicate rgb_front entry for %s, keeping the first one found", video_id)
            continue
        index[video_id] = info
    logger.info("Indexed %d rgb_front video entries in the archive", len(index))
    return index


def _has_valid_local_header(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> bool:
    """Confirms the entry's recorded byte offset actually points at a
    local file header in this physical file, before attempting to read
    it. This is what catches an incomplete multi-volume archive instead
    of raising mid-extraction."""
    archive.fp.seek(info.header_offset)
    return archive.fp.read(len(_LOCAL_HEADER_SIGNATURE)) == _LOCAL_HEADER_SIGNATURE


def _local_header_data_offset(archive: zipfile.ZipFile, info: zipfile.ZipInfo) -> int:
    """Returns the byte offset where this entry's compressed data starts,
    by reading its own local file header (its filename/extra field
    lengths can differ slightly from the central directory copy)."""
    archive.fp.seek(info.header_offset)
    header = archive.fp.read(_LOCAL_HEADER_STRUCT.size)
    *_rest, fname_len, extra_len = _LOCAL_HEADER_STRUCT.unpack(header)
    return info.header_offset + _LOCAL_HEADER_STRUCT.size + fname_len + extra_len


def extract_video(archive: zipfile.ZipFile, info: zipfile.ZipInfo, output_dir: Path) -> Path:
    """Streams one archive member straight to disk under its flat
    basename (not the archive's internal raw_videos/... path).

    Reads and decompresses the entry manually instead of via
    ZipFile.open(): this archive's central directory contains hundreds of
    entries with corrupted offsets (see module docstring), which trips
    zipfile's built-in "possible zip bomb" overlap guard for every entry
    it opens — including genuinely intact ones. That's safe to route
    around here because the entry has already passed
    _has_valid_local_header(), and the CRC-32 check below independently
    confirms the decompressed bytes are correct before the file is kept.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / Path(info.filename).name

    archive.fp.seek(_local_header_data_offset(archive, info))
    decompressor = None if info.compress_type == zipfile.ZIP_STORED else zlib.decompressobj(-15)
    remaining = info.compress_size
    crc = 0

    with open(destination, "wb") as target:
        while remaining > 0:
            chunk = archive.fp.read(min(remaining, 4 * 1024 * 1024))
            if not chunk:
                raise zipfile.BadZipFile(f"Unexpected end of data for {info.filename}")
            remaining -= len(chunk)
            block = chunk if decompressor is None else decompressor.decompress(chunk)
            crc = zlib.crc32(block, crc)
            target.write(block)
        if decompressor is not None:
            block = decompressor.flush()
            crc = zlib.crc32(block, crc)
            target.write(block)

    if (crc & 0xFFFFFFFF) != info.CRC:
        destination.unlink(missing_ok=True)
        raise zipfile.BadZipFile(f"CRC mismatch for {info.filename} (data likely from a missing archive volume)")

    return destination


def extract_selected(
    video_ids: list[str],
    archive: zipfile.ZipFile,
    output_dir: Path,
    verify_only: bool = False,
) -> pd.DataFrame:
    """Runs the full lookup -> validate -> extract loop for every
    requested VIDEO_ID and returns one report row per ID (never raises
    on an individual missing/corrupt video)."""
    index = build_rgb_front_index(archive)
    rows: list[dict] = []

    for video_id in tqdm(video_ids, desc="Extracting videos", unit="video"):
        info = index.get(video_id)

        if info is None:
            rows.append({"VIDEO_ID": video_id, "FOUND": False, "EXTRACTED_PATH": "", "NOTE": "not present in archive index"})
            continue

        if not _has_valid_local_header(archive, info):
            rows.append(
                {
                    "VIDEO_ID": video_id,
                    "FOUND": True,
                    "EXTRACTED_PATH": "",
                    "NOTE": "archive entry listed but data offset invalid "
                    "(likely a missing volume of a split archive)",
                }
            )
            continue

        if verify_only:
            rows.append({"VIDEO_ID": video_id, "FOUND": True, "EXTRACTED_PATH": "", "NOTE": "verified, not extracted (--verify-only)"})
            continue

        try:
            destination = extract_video(archive, info, output_dir)
            rows.append({"VIDEO_ID": video_id, "FOUND": True, "EXTRACTED_PATH": str(destination), "NOTE": ""})
        except (zipfile.BadZipFile, OSError) as exc:
            rows.append({"VIDEO_ID": video_id, "FOUND": True, "EXTRACTED_PATH": "", "NOTE": f"extraction failed: {exc}"})

    return pd.DataFrame(rows, columns=REPORT_COLUMNS)


def save_report(report: pd.DataFrame, output_path: Path | str) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(output_path, index=False)
    logger.info("Saved extraction report to %s", output_path)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract selected How2Sign rgb_front videos from a ZIP archive")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="selected_video_clips.csv path")
    parser.add_argument("--zip", required=True, help="Path to the How2Sign raw-video ZIP archive")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--report", default=str(DEFAULT_REPORT))
    parser.add_argument("--verify-only", action="store_true", help="Check what's extractable without writing any video files")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    video_ids = load_video_ids(args.csv)

    with open_archive(args.zip) as archive:
        report = extract_selected(video_ids, archive, Path(args.output_dir), verify_only=args.verify_only)

    save_report(report, args.report)

    found = int(report["FOUND"].sum())
    extracted = int((report["EXTRACTED_PATH"] != "").sum())
    print(f"{len(report)} requested | {found} found in archive index | {extracted} actually extracted")


if __name__ == "__main__":
    main()
