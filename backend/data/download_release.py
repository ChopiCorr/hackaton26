"""Install a pinned GitHub Release dataset using only the Python standard library."""

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.request import Request, urlopen

DEFAULT_MANIFEST = Path(__file__).with_name("release.json")
MARKER_NAME = ".release.json"


def relative_path(name: str) -> Path:
    """Reject paths that cannot represent a regular file inside the dataset."""
    path = PurePosixPath(name)
    if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"Invalid dataset path: {name!r}")
    return Path(*path.parts)


@dataclass(frozen=True)
class DatasetRelease:
    version: str
    url: str
    sha256: str
    files: dict[str, int]

    @classmethod
    def load(cls, manifest: Path) -> DatasetRelease:
        release = cls(**json.loads(manifest.read_text(encoding="utf-8")))
        if not release.version or not re.fullmatch(r"[0-9a-f]{64}", release.sha256):
            raise ValueError("The manifest must specify a version and SHA-256 digest")
        if not release.url.startswith(("https://", "http://")) or not release.files:
            raise ValueError("The manifest must specify a download URL and file sizes")
        for name, size in release.files.items():
            relative_path(name)
            if not isinstance(size, int) or size <= 0:
                raise ValueError(f"Invalid expected file size: {name}")
        return release


def files_complete(directory: Path, release: DatasetRelease) -> bool:
    """Check expected files and sizes without re-reading large datasets at startup."""
    return all(
        (directory / name).is_file() and (directory / name).stat().st_size == size
        for name, size in release.files.items()
    )


def already_installed(data_dir: Path, release: DatasetRelease) -> bool:
    try:
        marker = json.loads((data_dir / MARKER_NAME).read_text(encoding="utf-8"))
        return marker == asdict(release) and files_complete(data_dir, release)
    except OSError, ValueError:
        return False


def download_archive(release: DatasetRelease, destination: Path) -> None:
    print(f"Downloading {release.version}: {release.url}", flush=True)
    digest = hashlib.sha256()
    request = Request(release.url, headers={"User-Agent": "EV-Battery-Forensics/0.1"})
    with urlopen(request, timeout=60) as response, destination.open("wb") as output:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
            output.write(chunk)
    if digest.hexdigest() != release.sha256:
        raise ValueError(
            "Dataset archive SHA-256 mismatch; no dataset files were installed"
        )
    print("Archive SHA-256 verified.", flush=True)


def extract_archive(archive: Path, destination: Path, release: DatasetRelease) -> None:
    """Validate the data/ archive layout and extract into a temporary directory."""
    with zipfile.ZipFile(archive) as source:
        members = {}
        for member in source.infolist():
            path = relative_path(member.filename)
            if path.parts[0] != "data":
                raise ValueError(f"Archive entry is outside data/: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Archive contains a symbolic link: {member.filename}")
            if member.is_dir():
                continue
            name = path.relative_to("data").as_posix()
            if name in members or release.files.get(name) != member.file_size:
                raise ValueError(f"Unexpected archive file or size: {member.filename}")
            members[name] = member
        if members.keys() != release.files.keys():
            raise ValueError(
                "Archive does not contain all files listed in the manifest"
            )
        for name, member in members.items():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
    if not files_complete(destination, release):
        raise ValueError("Extracted dataset is incomplete")


def install_release(
    manifest: Path = DEFAULT_MANIFEST,
    data_dir: Path = Path("data"),
    *,
    force: bool = False,
) -> bool:
    """Return True after installation, or False if this release is already present."""
    release = DatasetRelease.load(manifest)
    data_dir = data_dir.resolve()
    if not force and already_installed(data_dir, release):
        print(
            f"Dataset {release.version} is already installed in {data_dir}.", flush=True
        )
        return False

    data_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".download-", dir=data_dir) as temporary:
        work = Path(temporary)
        archive = work / "datasets.zip"
        staged = work / "extracted"
        download_archive(release, archive)
        extract_archive(archive, staged, release)

        # Publish only a fully downloaded and validated archive; preserve unrelated files.
        targets = [data_dir / name for name in release.files]
        if any(not target.resolve().is_relative_to(data_dir) for target in targets):
            raise ValueError("A dataset destination resolves outside DATA_DIR")
        marker = data_dir / MARKER_NAME
        marker.unlink(missing_ok=True)
        for name, target in zip(release.files, targets, strict=True):
            target.parent.mkdir(parents=True, exist_ok=True)
            (staged / name).replace(target)
        staged_marker = work / "release.json"
        staged_marker.write_text(
            json.dumps(asdict(release), indent=2) + "\n", encoding="utf-8"
        )
        staged_marker.replace(marker)

    print(f"Dataset {release.version} installed in {data_dir}.", flush=True)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--data-dir", type=Path, default=os.environ.get("DATA_DIR", "data")
    )
    parser.add_argument(
        "--force", action="store_true", help="download and install again"
    )
    args = parser.parse_args()
    try:
        install_release(args.manifest, args.data_dir, force=args.force)
    except (OSError, ValueError, TypeError, URLError, zipfile.BadZipFile) as error:
        print(f"Dataset setup failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
