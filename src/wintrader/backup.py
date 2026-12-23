"""Backup and restore of the file-based state.

What is archived (``ops.backup.include``): the Parquet store (market data, the
prediction log, the missed-forecast log), result tables and the holdout audit log,
reports, the code with its Git history, and - without Docker - the local MLflow database
and model files. ``.env`` holds secrets and is left out. With Docker
the registry lives in PostgreSQL and is dumped by the ``backup`` service instead.

An archive is a ``.tar.gz`` next to a ``.sha256`` file. ``restore`` verifies the
checksum first and refuses to unpack over existing files unless told to.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import tarfile
import tempfile
from pathlib import Path

import pandas as pd

from wintrader.config import AppConfig

log = logging.getLogger(__name__)
PREFIX = "wintrader-"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sqlite_snapshot(db: Path, into: Path) -> Path:
    """A consistent copy of a SQLite database that may be in use right now."""
    target = into / db.name
    src, dst = sqlite3.connect(db), sqlite3.connect(target)
    try:
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError(f"Invalid SQLite snapshot of {db.name}")
    finally:
        src.close()
        dst.close()
    return target


def create_backup(cfg: AppConfig, now: pd.Timestamp | None = None, root: Path | None = None
                  ) -> Path:
    """Write one archive of everything in ``ops.backup.include`` that exists, then drop
    all but the newest ``keep`` archives. Paths are stored relative to ``root`` (the
    working directory), so a restore recreates the same layout."""
    b = cfg.ops.backup
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    root = Path(root) if root is not None else Path.cwd()
    out_dir = Path(b.dir) if Path(b.dir).is_absolute() else root / b.dir
    out_dir.mkdir(parents=True, exist_ok=True)
    archive = out_dir / f"{PREFIX}{now:%Y%m%dT%H%M%SZ}.tar.gz"
    partial = archive.with_suffix(".partial")
    with tempfile.TemporaryDirectory() as tmp, tarfile.open(partial, "w:gz") as tar:
        for item in b.include:
            path = item if Path(item).is_absolute() else root / item
            if not path.exists():
                continue
            for entry in ([path] if path.is_file() else [path, *path.rglob("*")]):
                if "__pycache__" in entry.parts:
                    continue
                name = (Path(item) / entry.relative_to(path)).as_posix()
                if entry.name.endswith(("-wal", "-shm", "-journal")):
                    continue
                if entry.is_file() and entry.suffix in {".db", ".sqlite"}:
                    with tempfile.TemporaryDirectory(dir=tmp) as work:
                        tar.add(_sqlite_snapshot(entry, Path(work)), arcname=name)
                else:
                    tar.add(entry, arcname=name, recursive=False)
    partial.replace(archive)  # an interrupted backup never looks like a finished one
    archive.with_suffix(".sha256").write_text(_sha256(archive), encoding="ascii")
    for old in sorted(out_dir.glob(f"{PREFIX}*.tar.gz"))[:-b.keep]:
        old.unlink()
        old.with_suffix(".sha256").unlink(missing_ok=True)
    log.info("backup written: %s (%.1f MB)", archive, archive.stat().st_size / 1e6)
    return archive


def latest_backup(cfg: AppConfig, root: Path | None = None) -> Path | None:
    b = cfg.ops.backup
    out_dir = Path(b.dir) if Path(b.dir).is_absolute() else (root or Path.cwd()) / b.dir
    found = sorted(out_dir.glob(f"{PREFIX}*.tar.gz"))
    return found[-1] if found else None


def restore(archive: Path, target: Path, force: bool = False) -> list[str]:
    """Unpack ``archive`` into ``target`` and return the top-level names restored.

    Raises if the checksum does not match, or if anything the archive contains already
    exists in ``target`` and ``force`` is not set (nothing is unpacked in either case)."""
    archive, target = Path(archive), Path(target)
    checksum = archive.with_suffix(".sha256")
    if not checksum.exists():
        raise FileNotFoundError(f"no checksum file next to {archive.name}")
    if checksum.read_text(encoding="ascii").strip() != _sha256(archive):
        raise ValueError(f"{archive.name} does not match its checksum: refusing to restore")
    with tarfile.open(archive, "r:gz") as tar:
        top = sorted({m.name.split("/")[0] for m in tar.getmembers()})
        clash = [name for name in top if (target / name).exists()]
        if clash and not force:
            raise FileExistsError(
                f"{', '.join(clash)} already exist in {target}; restore into an empty "
                "folder, or pass force to overwrite")
        target.mkdir(parents=True, exist_ok=True)
        tar.extractall(target, filter="data")  # rejects absolute paths and links out
    return top

def site_snapshot(db: Path, folder: Path, keep: int = 14) -> None:
    """Take at most one verified recorder snapshot per UTC date, independent of ML jobs."""
    if not db.is_file() or keep < 1:
        return
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / f"pulse-{pd.Timestamp.now(tz='UTC'):%Y%m%d}.sqlite"
    if target.exists():
        return
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        _sqlite_snapshot(db, Path(tmp)).replace(target)
    for old in sorted(folder.glob("pulse-[0-9]" + "[0-9]" * 7 + ".sqlite"))[:-keep]:
        old.unlink()
