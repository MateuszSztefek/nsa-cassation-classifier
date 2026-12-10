"""Download the JuDDGES/pl-nsa dataset from Hugging Face at a pinned revision.

The dataset is a set of parquet files (about 31 GB). They are stored exactly as
published, so that every later step can be re-run offline and everyone on the
team works on the same bytes.

Layout under ``NSA_RAW_DIR`` (see :mod:`nsa_cassation.config`)::

    data/data_0.parquet ...   the dataset files, unchanged
    README.md                 the dataset card at the same revision
    _meta.json                revision, download time, and per file: size,
                              SHA-256 and number of rows

A file counts as complete only once its SHA-256 matches the one Hugging Face
publishes for it and it is recorded in ``_meta.json``. Re-running the command
skips complete files, so an interrupted download can be resumed.

Usage::

    nsa-download
    nsa-download --limit 1          # smallest file only, to try the pipeline
    nsa-download --out D:/nsa-raw
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError

from nsa_cassation import config

log = logging.getLogger(__name__)

META_NAME = "_meta.json"
CARD_NAME = "README.md"
# Space kept free on the target drive on top of what the download needs.
DISK_MARGIN_BYTES = 1024**3


@dataclass(frozen=True)
class RemoteFile:
    """A file of the dataset repository as listed by Hugging Face."""

    path: str
    size: int
    sha256: str | None  # published only for LFS files, which all parquet files are


def file_index(path: str) -> int:
    """Number in a ``data/data_<n>.parquet`` path, used to order the files."""
    match = re.fullmatch(r"data/data_(\d+)\.parquet", path)
    if match is None:
        raise ValueError(f"unexpected dataset file name: {path}")
    return int(match.group(1))


def select_files(files: list[RemoteFile], limit: int | None = None) -> list[RemoteFile]:
    """Order parquet files by their number; with ``limit``, keep the smallest ones."""
    if limit is not None:
        files = sorted(files, key=lambda f: f.size)[:limit]
    return sorted(files, key=lambda f: file_index(f.path))


def sha256_of(path: Path, chunk_size: int = 8 * 1024**2) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def is_complete(remote: RemoteFile, out_dir: Path, meta: dict[str, Any]) -> bool:
    """True if ``_meta.json`` records the file with the published hash and it is on disk."""
    record = meta.get("files", {}).get(remote.path)
    local = out_dir / remote.path
    return (
        record is not None
        and record.get("sha256") == remote.sha256
        and local.is_file()
        and local.stat().st_size == remote.size
    )


def missing_bytes(files: list[RemoteFile], out_dir: Path, meta: dict[str, Any]) -> int:
    """Bytes still to download, counting incomplete files in full."""
    return sum(f.size for f in files if not is_complete(f, out_dir, meta))


def read_meta(out_dir: Path) -> dict[str, Any]:
    path = out_dir / META_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_meta(out_dir: Path, meta: dict[str, Any]) -> None:
    """Write ``_meta.json`` atomically."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / (META_NAME + ".part")
    tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out_dir / META_NAME)


def list_remote_files(api: HfApi, repo_id: str, revision: str) -> list[RemoteFile]:
    """Parquet files of the dataset at ``revision``."""
    entries = api.list_repo_tree(repo_id, path_in_repo="data", repo_type="dataset", revision=revision)
    return [
        RemoteFile(e.path, e.size, e.lfs.sha256 if e.lfs else None)
        for e in entries
        if e.path.endswith(".parquet")
    ]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def download(
    out_dir: Path,
    repo_id: str = config.HF_DATASET,
    revision: str = config.HF_REVISION,
    limit: int | None = None,
) -> dict[str, Any]:
    """Download the dataset into ``out_dir`` and return the contents of ``_meta.json``."""
    api = HfApi(token=False)  # public dataset, no credentials sent
    commit = api.dataset_info(repo_id, revision=revision).sha
    files = select_files(list_remote_files(api, repo_id, commit), limit)
    if not files:
        raise RuntimeError(f"no parquet files found in {repo_id}@{commit}")
    unhashed = [f.path for f in files if f.sha256 is None]
    if unhashed:
        raise RuntimeError(f"no published SHA-256 for {unhashed}, cannot verify the download")

    meta = read_meta(out_dir)
    if meta and (meta.get("repo_id"), meta.get("revision")) != (repo_id, commit):
        raise RuntimeError(
            f"{out_dir} holds {meta.get('repo_id')}@{meta.get('revision')}, "
            f"refusing to mix it with {repo_id}@{commit}; use another --out"
        )
    meta.setdefault("started_at", now())
    meta.update({"repo_id": repo_id, "revision": commit})
    meta.setdefault("files", {})

    out_dir.mkdir(parents=True, exist_ok=True)
    needed = missing_bytes(files, out_dir, meta)
    free = shutil.disk_usage(out_dir).free
    log.info(
        "%s@%s: %d files, %.1f GB to download, %.1f GB free in %s",
        repo_id,
        commit[:12],
        len(files),
        needed / 1e9,
        free / 1e9,
        out_dir,
    )
    if needed + DISK_MARGIN_BYTES > free:
        raise RuntimeError(
            f"not enough disk space in {out_dir}: {needed / 1e9:.1f} GB needed, "
            f"{free / 1e9:.1f} GB free; set DATA_DIR or --out to a larger drive"
        )

    def fetch(filename: str) -> Path:
        return Path(
            hf_hub_download(
                repo_id,
                filename,
                repo_type="dataset",
                revision=commit,
                local_dir=out_dir,
                token=False,
            )
        )

    fetch(CARD_NAME)
    for number, remote in enumerate(files, start=1):
        if is_complete(remote, out_dir, meta):
            log.info("[%d/%d] %s already complete", number, len(files), remote.path)
            continue
        log.info(
            "[%d/%d] %s (%.0f MB), %.1f of %.1f GB still to download",
            number,
            len(files),
            remote.path,
            remote.size / 1e6,
            missing_bytes(files, out_dir, meta) / 1e9,
            needed / 1e9,
        )
        local = fetch(remote.path)
        digest = sha256_of(local)
        if digest != remote.sha256:
            raise RuntimeError(
                f"{local} is corrupted: SHA-256 {digest}, expected {remote.sha256}; "
                "delete the file and run the command again"
            )
        meta["files"][remote.path] = {
            "size": local.stat().st_size,
            "sha256": digest,
            "rows": pq.ParquetFile(local).metadata.num_rows,
        }
        write_meta(out_dir, meta)

    selected = {f.path for f in files}
    recorded = [meta["files"][f.path] for f in files]
    meta.update(
        {
            "finished_at": now(),
            "complete": limit is None and set(meta["files"]) == selected,
            "total_files": len(meta["files"]),
            "total_bytes": sum(r["size"] for r in meta["files"].values()),
            "total_rows": sum(r["rows"] for r in meta["files"].values()),
            "columns": pq.ParquetFile(out_dir / files[0].path).schema_arrow.names,
        }
    )
    write_meta(out_dir, meta)
    log.info(
        "done: %d files, %.1f GB, %d rows in this run's selection; %d rows on disk in total",
        len(recorded),
        sum(r["size"] for r in recorded) / 1e9,
        sum(r["rows"] for r in recorded),
        meta["total_rows"],
    )
    return meta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nsa-download",
        description="Download the JuDDGES/pl-nsa dataset from Hugging Face at a pinned revision.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=config.NSA_RAW_DIR,
        help="target directory (default: $DATA_DIR/raw/pl-nsa)",
    )
    parser.add_argument(
        "--revision",
        default=config.HF_REVISION,
        help="dataset commit to download (default: the revision pinned in config.py)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        metavar="N",
        help="download only the N smallest files, for trying the pipeline",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        stream=sys.stderr,
    )
    if not args.verbose:
        for name in ("httpx", "httpx2"):  # one line per request otherwise
            logging.getLogger(name).setLevel(logging.WARNING)
    try:
        download(args.out, revision=args.revision, limit=args.limit)
    except (RuntimeError, HfHubHTTPError) as exc:
        log.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
