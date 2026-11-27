"""Build the source-only platform bundle and its standalone installer in dist/."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent.parent
# Explicit files, not globs: local experiments, data, and ignored files must never leak.
SOURCES = (
    ".gitignore",
    ".python-version",
    "README.md",
    "justfile",
    "pyproject.toml",
    "uv.lock",
    "report/main.typ",
    "scripts/pack.py",
    "scripts/smoke.py",
    "scripts/unpack.py",
    "trindet/__init__.py",
    "trindet/__main__.py",
    "trindet/data.py",
    "trindet/engine.py",
    "trindet/ensemble.py",
    "trindet/focus.py",
    "trindet/metrics.py",
    "trindet/model.py",
    "trindet/regions.py",
    "trindet/submission.py",
    "trindet/views.py",
)


def pack() -> Path:
    dist = ROOT / "dist"
    if dist.is_symlink():
        raise ValueError("refusing symlinked dist directory")
    dist.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=dist) as temporary:
        bundle = Path(temporary) / "TriNDet.zip"
        installer = Path(temporary) / "unpack.py"
        with ZipFile(bundle, "x") as archive:
            for name in SOURCES:
                source = ROOT / name
                if source.resolve() != source or not source.is_file():
                    raise ValueError(f"missing or symlinked source file: {name}")
                contents = source.read_bytes()
                entry = ZipInfo(name)  # Fixed timestamp, mode, and order for reproducibility.
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, contents, compress_type=ZIP_DEFLATED)
                if name == "scripts/unpack.py":
                    installer.write_bytes(contents)
        installer.replace(dist / installer.name)
        return bundle.replace(dist / bundle.name)


if __name__ == "__main__":
    print(pack())
