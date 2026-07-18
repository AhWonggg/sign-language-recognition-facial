"""Builds a small How2Sign training clip set directly from a split ZIP
archive, without ever extracting the full dataset to disk.

Pipeline: archive -> locate one source video -> crop the needed sentence
timestamp(s) -> save only the clip -> delete the temporary source video.
At most one full source video (a few hundred MB) exists on disk at a
time; the archive itself (which can be hundreds of GB across volumes) is
never extracted or reassembled.

Input:  data/metadata/selected_video_clips.csv
        (VIDEO_ID, START_TIME, END_TIME, SENTENCE, CATEGORY)
        the FINAL volume of a How2Sign split archive, e.g.
        train_raw_videos.zip (with train_raw_videos.z01, .z02, ... as
        siblings in the same folder — present ones are used automatically,
        absent ones are reported, never guessed at)
Output: data/processed/clips/<video_id>_<start>_<end>.mp4
        data/metadata/clip_manifest.csv
        reports/preprocessing/extraction_report.csv
        reports/preprocessing/missing_videos_report.csv

Usage:
    python -m src.preprocessing.extract_and_crop_how2sign --zip "D:\\School\\Capstone\\train_raw_videos.zip"

Archive format note: How2Sign's raw-video download is a PKZIP *split*
archive (train_raw_videos.z01, .z02, ... .zip). Python's zipfile module
cannot read split archives at all — it only accepts a single physical
file. This module implements a minimal disk-spanning reader instead: it
reads the ZIP64 end-of-central-directory locator (always in the last
volume) to learn how many volumes the archive was originally split into,
maps each available train_raw_videos.zNN file to its disk number, and
resolves every central-directory entry's disk-relative offset against a
synthesized per-volume offset table. Entries whose bytes fall on a volume
you don't have are reported by exact filename (e.g. "missing volume:
train_raw_videos.z06") rather than silently skipped or guessed at.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import struct
import subprocess
import zlib
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from src import config

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_CSV = config.DATA_METADATA_DIR / "selected_video_clips.csv"
DEFAULT_CLIPS_DIR = config.DATA_CLIPS_DIR
DEFAULT_TEMP_DIR = config.DATA_RAW_TMP_DIR
DEFAULT_MANIFEST = config.DATA_METADATA_DIR / "clip_manifest.csv"
DEFAULT_EXTRACTION_REPORT = config.PREPROCESSING_REPORTS_DIR / "extraction_report.csv"
DEFAULT_MISSING_REPORT = config.PREPROCESSING_REPORTS_DIR / "missing_videos_report.csv"

REQUIRED_CSV_COLUMNS = {"VIDEO_ID", "START_TIME", "END_TIME", "SENTENCE", "CATEGORY"}
MANIFEST_COLUMNS = ["clip_path", "VIDEO_ID", "START_TIME", "END_TIME", "SENTENCE", "CATEGORY"]
EXTRACTION_REPORT_COLUMNS = ["VIDEO_ID", "FOUND", "CLIPS_TOTAL", "CLIPS_DONE", "NOTE"]

FFMPEG_PRESET = "veryfast"
FFMPEG_CRF = 20

_RGB_FRONT_PATTERN = re.compile(r"^(?P<video_id>.+)-\d+-rgb_front\.mp4$")
_SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_-]")

# --- Low-level ZIP64 struct layouts (see APPNOTE.TXT) ------------------------
_EOCD_SIG = b"PK\x05\x06"
_EOCD64_LOCATOR_SIG = b"PK\x06\x07"
_EOCD64_SIG = b"PK\x06\x06"
_CD_SIG = b"PK\x01\x02"
_LOCAL_SIG = b"PK\x03\x04"
_ZIP64_EXTRA_TAG = 1

_EOCD_STRUCT = struct.Struct("<4s4H2IH")
_EOCD64_LOCATOR_STRUCT = struct.Struct("<4sIQI")
_EOCD64_STRUCT = struct.Struct("<4sQHHIIQQQQ")
_CD_STRUCT = struct.Struct("<4s6H3I5H2I")  # fixed 46-byte part of a central directory record
_LOCAL_STRUCT = struct.Struct("<4s5H3I2H")  # fixed 30-byte part of a local file header


class MissingVolumeError(RuntimeError):
    """Raised when an entry's data lives on a split-archive volume that
    isn't available on disk."""

    def __init__(self, video_id: str, volume_name: str):
        super().__init__(f"{video_id} needs volume {volume_name}, which is not present")
        self.video_id = video_id
        self.volume_name = volume_name


class BadArchiveEntry(RuntimeError):
    """Raised for structural/CRC problems that aren't a missing volume."""


class FfmpegError(RuntimeError):
    """Raised when ffmpeg fails to produce the requested clip."""


@dataclass
class _ZipEntry:
    disk_start: int
    header_offset: int
    compress_size: int
    uncompressed_size: int
    compress_type: int
    crc32: int


class MultiVolumeZipArchive:
    """Reads a PKZIP split archive (train_raw_videos.z01 ... .zip) as a
    single logical archive, using only whichever volume files are
    actually present on disk. Never reassembles or extracts the archive
    as a whole — only the specific entries you ask for via extract_to()."""

    def __init__(self, final_volume_path: Path):
        self.zip_path = Path(final_volume_path)
        if not self.zip_path.exists():
            raise FileNotFoundError(f"Archive final volume not found: {self.zip_path}")

        eocd = self._read_eocd()
        self.total_disks: int = eocd["total_disks"]
        self.last_disk: int = self.total_disks - 1
        self.disk_files: dict[int, Path] = self._discover_volumes()
        self.split_size: int = self._detect_split_size()
        self.disk_sizes: list[int] = [self.split_size] * self.last_disk + [self.zip_path.stat().st_size]
        self.disk_base: list[int] = [sum(self.disk_sizes[:i]) for i in range(self.total_disks)]

        logger.info(
            "Archive spans %d volumes; %d present (%s)",
            self.total_disks,
            len(self.disk_files),
            ", ".join(self.volume_filename_for_disk(d) for d in sorted(self.disk_files)),
        )

        self.index: dict[str, _ZipEntry] = self._read_central_directory(
            eocd["disk_cd_start"], eocd["cd_offset"], eocd["cd_size"]
        )
        logger.info("Indexed %d rgb_front video entries in the archive", len(self.index))

    # -- bootstrap -----------------------------------------------------------

    def _base_stem(self) -> str:
        return self.zip_path.stem  # "train_raw_videos.zip" -> "train_raw_videos"

    def _read_eocd(self) -> dict:
        """Reads the end-of-central-directory records directly from the
        final-volume file (a plain local read — no disk-spanning needed,
        since these records always live in the last volume by
        construction)."""
        size = self.zip_path.stat().st_size
        tail_len = min(size, 128 * 1024)
        with open(self.zip_path, "rb") as fh:
            fh.seek(-tail_len, 2)
            tail = fh.read(tail_len)

        eocd_idx = tail.rfind(_EOCD_SIG)
        if eocd_idx == -1:
            raise BadArchiveEntry(f"No end-of-central-directory record found in {self.zip_path}")

        locator_idx = eocd_idx - _EOCD64_LOCATOR_STRUCT.size
        if locator_idx >= 0 and tail[locator_idx : locator_idx + 4] == _EOCD64_LOCATOR_SIG:
            _sig, _eocd64_disk, eocd64_offset, total_disks = _EOCD64_LOCATOR_STRUCT.unpack(
                tail[locator_idx : locator_idx + _EOCD64_LOCATOR_STRUCT.size]
            )
            with open(self.zip_path, "rb") as fh:
                fh.seek(eocd64_offset)
                eocd64_bytes = fh.read(_EOCD64_STRUCT.size)
            (_sig2, _sz, _cv, _rv, _dn, disk_cd_start, _et, _et2, cd_size, cd_offset) = _EOCD64_STRUCT.unpack(
                eocd64_bytes
            )
            return {
                "total_disks": total_disks,
                "disk_cd_start": disk_cd_start,
                "cd_offset": cd_offset,
                "cd_size": cd_size,
            }

        # Non-ZIP64 fallback (won't be exercised by How2Sign's multi-GB
        # archives, but keeps a single-volume archive readable too).
        _sig, _disk_no, disk_cd_start, _entries_this, _entries_total, cd_size, cd_offset, _comment = (
            _EOCD_STRUCT.unpack(tail[eocd_idx : eocd_idx + _EOCD_STRUCT.size])
        )
        return {"total_disks": 1, "disk_cd_start": disk_cd_start, "cd_offset": cd_offset, "cd_size": cd_size}

    def _discover_volumes(self) -> dict[int, Path]:
        stem = self._base_stem()
        pattern = re.compile(rf"^{re.escape(stem)}\.z(\d+)$", re.IGNORECASE)
        disk_files: dict[int, Path] = {self.last_disk: self.zip_path}
        for candidate in self.zip_path.parent.iterdir():
            match = pattern.match(candidate.name)
            if match:
                disk_files[int(match.group(1)) - 1] = candidate  # .z01 -> disk 0
        return disk_files

    def _detect_split_size(self) -> int:
        """Volume size for every disk except the last, taken from any
        available non-final volume (they're all the same fixed size by
        construction). Falls back to the final volume's own size if no
        earlier volume is available — only correct when the archive was
        never actually split, so a warning is logged."""
        for disk in sorted(self.disk_files):
            if disk != self.last_disk:
                return self.disk_files[disk].stat().st_size
        logger.warning(
            "No non-final volume available to measure the split size from; "
            "central-directory offsets will only resolve correctly if this "
            "archive was never actually split."
        )
        return self.zip_path.stat().st_size

    # -- disk-spanning I/O -----------------------------------------------------

    def read_at(self, virtual_offset: int, size: int) -> tuple[bytes, int | None]:
        """Reads `size` bytes starting at a virtual (whole-archive)
        offset, transparently crossing volume boundaries. Returns
        (bytes_read, None) on success, or (partial_bytes, missing_disk)
        the moment a required volume isn't available."""
        out = bytearray()
        pos = virtual_offset
        remaining = size
        while remaining > 0:
            disk = _locate_disk(self.disk_base, pos)
            if disk not in self.disk_files:
                return bytes(out), disk
            local_offset = pos - self.disk_base[disk]
            local_remaining = self.disk_sizes[disk] - local_offset
            to_read = min(remaining, local_remaining)
            with open(self.disk_files[disk], "rb") as fh:
                fh.seek(local_offset)
                chunk = fh.read(to_read)
            if not chunk:
                break
            out.extend(chunk)
            pos += len(chunk)
            remaining -= len(chunk)
        return bytes(out), None

    def volume_filename_for_disk(self, disk_number: int) -> str:
        if disk_number == self.last_disk:
            return self.zip_path.name
        return f"{self._base_stem()}.z{disk_number + 1:02d}"

    # -- central directory -----------------------------------------------------

    def _read_central_directory(self, disk_cd_start: int, cd_offset: int, cd_size: int) -> dict[str, _ZipEntry]:
        true_cd_start = self.disk_base[disk_cd_start] + cd_offset
        cd_bytes, missing = self.read_at(true_cd_start, cd_size)
        if missing is not None:
            raise BadArchiveEntry(
                f"The central directory itself needs volume {self.volume_filename_for_disk(missing)}, "
                "which isn't available — the archive can't be indexed at all without it "
                "(normally this is the last volume, i.e. the .zip you passed in)."
            )

        index: dict[str, _ZipEntry] = {}
        offset = 0
        while offset + 4 <= len(cd_bytes) and cd_bytes[offset : offset + 4] == _CD_SIG:
            fields = _CD_STRUCT.unpack(cd_bytes[offset : offset + _CD_STRUCT.size])
            (_sig, _vmade, _vneed, _flag, method, _mtime, _mdate, crc, csize, usize,
             fname_len, extra_len, comment_len, disk_start, _iattr, _eattr, hdr_off) = fields

            name_start = offset + _CD_STRUCT.size
            fname = cd_bytes[name_start : name_start + fname_len]
            extra = cd_bytes[name_start + fname_len : name_start + fname_len + extra_len]
            disk_start, hdr_off, csize, usize = _resolve_zip64_extra(extra, disk_start, hdr_off, csize, usize)

            match = _RGB_FRONT_PATTERN.match(Path(fname.decode("utf-8", "replace")).name)
            if match:
                video_id = match.group("video_id")
                if video_id not in index:
                    index[video_id] = _ZipEntry(disk_start, hdr_off, csize, usize, method, crc)

            offset = name_start + fname_len + extra_len + comment_len

        return index

    # -- extraction -----------------------------------------------------------

    def extract_to(self, video_id: str, destination: Path) -> None:
        """Streams one archive member's data to `destination`, decoding
        it and verifying its CRC-32 before keeping the file. Raises
        MissingVolumeError if the data lives on a volume you don't have,
        or BadArchiveEntry for any other structural problem."""
        entry = self.index[video_id]
        if entry.disk_start not in self.disk_files:
            raise MissingVolumeError(video_id, self.volume_filename_for_disk(entry.disk_start))

        true_header_offset = self.disk_base[entry.disk_start] + entry.header_offset
        header, missing = self.read_at(true_header_offset, _LOCAL_STRUCT.size)
        if missing is not None:
            raise MissingVolumeError(video_id, self.volume_filename_for_disk(missing))
        if header[:4] != _LOCAL_SIG:
            raise BadArchiveEntry(f"No local file header at the resolved offset for {video_id}")

        *_rest, fname_len, extra_len = _LOCAL_STRUCT.unpack(header)
        data_start = true_header_offset + _LOCAL_STRUCT.size + fname_len + extra_len

        decompressor = None if entry.compress_type == 0 else zlib.decompressobj(-15)
        crc = 0
        pos = data_start
        remaining = entry.compress_size

        destination.parent.mkdir(parents=True, exist_ok=True)
        with open(destination, "wb") as target:
            while remaining > 0:
                chunk, missing = self.read_at(pos, min(remaining, 4 * 1024 * 1024))
                if missing is not None:
                    raise MissingVolumeError(video_id, self.volume_filename_for_disk(missing))
                if not chunk:
                    raise BadArchiveEntry(f"Unexpected end of data for {video_id}")
                pos += len(chunk)
                remaining -= len(chunk)
                block = chunk if decompressor is None else decompressor.decompress(chunk)
                crc = zlib.crc32(block, crc)
                target.write(block)
            if decompressor is not None:
                block = decompressor.flush()
                crc = zlib.crc32(block, crc)
                target.write(block)

        if (crc & 0xFFFFFFFF) != entry.crc32:
            destination.unlink(missing_ok=True)
            raise BadArchiveEntry(f"CRC mismatch for {video_id} (possible partial/corrupt volume)")


def _locate_disk(disk_base: list[int], pos: int) -> int:
    lo, hi = 0, len(disk_base) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if disk_base[mid] <= pos:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _resolve_zip64_extra(
    extra: bytes, disk_start: int, header_offset: int, compress_size: int, uncompressed_size: int
) -> tuple[int, int, int, int]:
    """Applies the ZIP64 extended-information extra field on top of the
    32-bit central directory fields, including the disk-start subfield
    that Python's own zipfile module doesn't parse at all (see module
    docstring) — that's the field this whole reader exists to use."""
    remaining = extra
    while len(remaining) >= 4:
        tag, length = struct.unpack("<HH", remaining[:4])
        if tag == _ZIP64_EXTRA_TAG:
            block = remaining[4 : 4 + length]
            cursor = 0
            if uncompressed_size == 0xFFFFFFFF:
                uncompressed_size, = struct.unpack_from("<Q", block, cursor)
                cursor += 8
            if compress_size == 0xFFFFFFFF:
                compress_size, = struct.unpack_from("<Q", block, cursor)
                cursor += 8
            if header_offset == 0xFFFFFFFF:
                header_offset, = struct.unpack_from("<Q", block, cursor)
                cursor += 8
            if disk_start == 0xFFFF:
                disk_start, = struct.unpack_from("<I", block, cursor)
                cursor += 4
        remaining = remaining[4 + length :]
    return disk_start, header_offset, compress_size, uncompressed_size


# --- ffmpeg cropping ----------------------------------------------------------


def check_ffmpeg_available() -> None:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError(
            "ffmpeg was not found on PATH. Install it "
            "(e.g. https://www.gyan.dev/ffmpeg/builds/ on Windows, add its bin/ "
            "folder to PATH) and confirm `ffmpeg -version` works in a new terminal "
            "before re-running this script."
        )


def crop_clip(source: Path, start: float, end: float, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    duration = max(end - start, 0.05)
    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", str(source), "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", FFMPEG_PRESET, "-crf", str(FFMPEG_CRF),
        "-c:a", "aac", "-movflags", "+faststart",
        str(destination),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0 or not destination.exists():
        destination.unlink(missing_ok=True)
        raise FfmpegError(result.stderr.strip()[-500:] or "ffmpeg exited with an error")


# --- pipeline orchestration -----------------------------------------------------


def load_selected_clips(csv_path: Path | str) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Selected-clips file not found: {csv_path}\n"
            "Run `python -m src.preprocessing.extract_video_clips` first."
        )
    df = pd.read_csv(csv_path)
    missing = REQUIRED_CSV_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}. Found: {list(df.columns)}")
    return df.drop_duplicates(subset=["VIDEO_ID", "START_TIME", "END_TIME"]).reset_index(drop=True)


def clip_filename(video_id: str, start: float, end: float) -> str:
    safe_id = _SAFE_NAME_PATTERN.sub("_", str(video_id))
    return f"{safe_id}_{start:.2f}_{end:.2f}.mp4"


def run_pipeline(
    df: pd.DataFrame, archive: MultiVolumeZipArchive, clips_dir: Path, temp_dir: Path
) -> pd.DataFrame:
    """Extracts+crops every clip that isn't already on disk (resume
    support), grouped by source video so each video is pulled from the
    archive at most once regardless of how many sentences it covers."""
    df = df.copy()
    df["clip_path"] = [
        str(clips_dir / clip_filename(row.VIDEO_ID, row.START_TIME, row.END_TIME)) for row in df.itertuples()
    ]

    report_rows: list[dict] = []
    groups = list(df.groupby("VIDEO_ID", sort=False))

    for video_id, group in tqdm(groups, desc="Processing videos", unit="video"):
        pending = group[~group["clip_path"].apply(lambda p: Path(p).exists())]
        done_count = len(group) - len(pending)

        if pending.empty:
            report_rows.append(
                {"VIDEO_ID": video_id, "FOUND": video_id in archive.index, "CLIPS_TOTAL": len(group),
                 "CLIPS_DONE": done_count, "NOTE": "already processed (resumed)"}
            )
            continue

        if video_id not in archive.index:
            report_rows.append(
                {"VIDEO_ID": video_id, "FOUND": False, "CLIPS_TOTAL": len(group),
                 "CLIPS_DONE": done_count, "NOTE": "not present in archive index"}
            )
            continue

        temp_path = temp_dir / f"{_SAFE_NAME_PATTERN.sub('_', str(video_id))}.mp4"
        try:
            archive.extract_to(video_id, temp_path)
        except MissingVolumeError as exc:
            report_rows.append(
                {"VIDEO_ID": video_id, "FOUND": True, "CLIPS_TOTAL": len(group),
                 "CLIPS_DONE": done_count, "NOTE": f"missing volume: {exc.volume_name}"}
            )
            continue
        except BadArchiveEntry as exc:
            report_rows.append(
                {"VIDEO_ID": video_id, "FOUND": True, "CLIPS_TOTAL": len(group),
                 "CLIPS_DONE": done_count, "NOTE": f"extraction failed: {exc}"}
            )
            continue

        crop_failures = []
        for row in pending.itertuples():
            try:
                crop_clip(temp_path, row.START_TIME, row.END_TIME, Path(row.clip_path))
                done_count += 1
            except FfmpegError as exc:
                crop_failures.append(str(exc))
                logger.warning("Crop failed for %s [%.2f-%.2f]: %s", video_id, row.START_TIME, row.END_TIME, exc)

        temp_path.unlink(missing_ok=True)
        note = "" if not crop_failures else f"{len(crop_failures)} clip(s) failed to crop"
        report_rows.append(
            {"VIDEO_ID": video_id, "FOUND": True, "CLIPS_TOTAL": len(group), "CLIPS_DONE": done_count, "NOTE": note}
        )

    df.attrs["clip_path_column"] = "clip_path"
    return df, pd.DataFrame(report_rows, columns=EXTRACTION_REPORT_COLUMNS)


def build_manifest(df: pd.DataFrame) -> pd.DataFrame:
    """Rebuilt from what's actually on disk (not just what happened this
    run), so the manifest stays correct across multiple resumed runs."""
    on_disk = df[df["clip_path"].apply(lambda p: Path(p).exists())]
    return on_disk[MANIFEST_COLUMNS]


def _directory_size_gb(path: Path) -> float:
    if not path.exists():
        return 0.0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024**3)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Crop only the needed How2Sign clips from a split ZIP archive")
    parser.add_argument("--csv", default=str(DEFAULT_CSV))
    parser.add_argument("--zip", required=True, help="Path to the FINAL volume, e.g. train_raw_videos.zip")
    parser.add_argument("--clips-dir", default=str(DEFAULT_CLIPS_DIR))
    parser.add_argument("--temp-dir", default=str(DEFAULT_TEMP_DIR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--extraction-report", default=str(DEFAULT_EXTRACTION_REPORT))
    parser.add_argument("--missing-report", default=str(DEFAULT_MISSING_REPORT))
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    check_ffmpeg_available()

    df = load_selected_clips(args.csv)
    archive = MultiVolumeZipArchive(Path(args.zip))

    clips_dir = Path(args.clips_dir)
    temp_dir = Path(args.temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    df, extraction_report = run_pipeline(df, archive, clips_dir, temp_dir)
    manifest = build_manifest(df)

    Path(args.manifest).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(args.manifest, index=False)
    extraction_report.to_csv(args.extraction_report, index=False)

    missing_report = extraction_report[extraction_report["CLIPS_DONE"] < extraction_report["CLIPS_TOTAL"]]
    missing_report.to_csv(args.missing_report, index=False)

    print(f"{len(manifest)}/{len(df)} clips ready in {clips_dir}")
    print(f"{len(missing_report)} videos have at least one unresolved clip -> see {args.missing_report}")
    print(f"clips_dir size: {_directory_size_gb(clips_dir):.2f} GB")


if __name__ == "__main__":
    main()
