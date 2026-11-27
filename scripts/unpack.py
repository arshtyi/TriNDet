"""Unpack the uploaded source bundle next to the ZIP, then remove the ZIP."""

import argparse
import re
import shutil
import stat
from pathlib import Path
from zipfile import ZipFile, ZipInfo

# The bundle contains source only. Bound extraction even for a malformed upload.
_MAX_SIZE = 32 * 1024 * 1024
_COMPONENT = re.compile(r"[A-Za-z0-9_.-]+")
_RESERVED = {"aux", "con", "nul", "prn"} | {
    f"{prefix}{n}" for prefix in ("com", "lpt") for n in range(1, 10)
}


def _members(archive: ZipFile) -> list[tuple[ZipInfo, Path]]:
    entries = archive.infolist()
    if not 0 < len(entries) <= 512 or sum(info.file_size for info in entries) > _MAX_SIZE:
        raise ValueError("empty or oversized source bundle")
    result = []
    files: set[str] = set()
    directories: set[str] = set()
    for info in entries:
        parts = info.orig_filename.split("/")
        if any(
            not _COMPONENT.fullmatch(part)
            or part.endswith(".")
            or part.split(".", 1)[0].lower() in _RESERVED
            for part in parts
        ):
            raise ValueError(f"unsafe archive path: {info.orig_filename!r}")
        kind = stat.S_IFMT(info.external_attr >> 16)
        if kind not in (0, stat.S_IFREG) or info.external_attr & 0x10 or info.flag_bits & 1:
            raise ValueError(f"not a regular unencrypted file: {info.orig_filename!r}")
        name = "/".join(parts).lower()
        parents = {"/".join(parts[:i]).lower() for i in range(1, len(parts))}
        if name in files or name in directories or not files.isdisjoint(parents):
            raise ValueError(f"conflicting archive path: {info.orig_filename!r}")
        files.add(name)
        directories.update(parents)
        result.append((info, Path(*parts)))
    return result


def unpack(bundle: Path) -> Path:
    dest = bundle.parent / "TriNDet"
    if bundle.name != "TriNDet.zip" or bundle.is_symlink() or not bundle.is_file():
        raise ValueError("expected a regular file named TriNDet.zip")
    if bundle.stat().st_size > _MAX_SIZE:
        raise ValueError("oversized source bundle")
    with ZipFile(bundle) as archive:
        members = _members(archive)
        dest.mkdir()  # Exclusive: never merge with or replace an existing destination.
        try:
            for info, relative in members:
                target = dest / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(info) as source, target.open("xb") as output:
                    shutil.copyfileobj(source, output)
                if target.stat().st_size != info.file_size:
                    raise ValueError(f"incomplete extraction: {info.filename!r}")
        except BaseException:
            shutil.rmtree(dest)
            raise
    bundle.unlink()
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=Path("TriNDet.zip"))
    print(unpack(parser.parse_args().archive))
