"""Check the study data ZIPs and restore them into the project. Standard library, Python 3.11+."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parent


def checksum(stream):
    return hashlib.file_digest(stream, "sha256").hexdigest()


def archives(folder):
    manifest = (ROOT / "data_checksums.sha256").read_text("ascii").splitlines()
    expected = {}
    for line in manifest:
        digest, name = line.split("  ", 1)
        expected[name] = digest
    parts = [name for name in expected if name.startswith("02_Trained_Models_")]
    if len(manifest) != 12 or len(expected) != 12 or len(parts) != 7:
        raise ValueError("Expected 12 data archives including seven model ZIPs")
    # Existing local copies may still have the original single archive.
    legacy = "02_Trained_Models.zip"
    if (folder / legacy).is_file() and not any((folder / n).exists() for n in parts):
        for name in parts:
            del expected[name]
        expected[legacy] = "dfd352d665f87d6e4d3a15be23bf507721656e40c7cb7392224baa9d3b342edd"
    for name, digest in sorted(expected.items()):
        if Path(name).name != name or not name.endswith(".zip"):
            raise ValueError("Invalid archive name")
        path = folder / name
        with path.open("rb") as f:
            if checksum(f) != digest:
                raise ValueError("SHA-256 mismatch: " + name)
        print(f"Verified {name}", flush=True)
        yield path


def destination(name):
    path = PurePosixPath(name)
    if ("\\" in name or ":" in name or path.is_absolute() or ".." in path.parts
            or not path.parts or path.parts[0] not in {
                "01_Code_and_Raw_Data", "02_Trained_Models", "03_Results", "04_Supplementary_Materials"}):
        raise ValueError("Invalid archive path: " + name)
    out = ROOT / path
    if out.is_symlink() or out.resolve() != out or not out.resolve().is_relative_to(ROOT):
        raise ValueError("Refusing a linked destination: " + name)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Directory containing the 12 study data ZIPs")
    p.add_argument("--verify-only", action="store_true", help="Only check the archive hashes")
    a = p.parse_args()
    files = list(archives(a.folder.expanduser().resolve()))
    if a.verify_only:
        return
    # Verify all archive digests before creating files. Never replace a conflicting file.
    seen = set()
    new = 0
    for path in files:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                out = destination(info.filename)
                if out in seen or info.is_dir():
                    raise ValueError("Unexpected duplicate or directory: " + info.filename)
                seen.add(out)
                if out.exists():
                    with out.open("rb") as local, archive.open(info) as source:
                        if checksum(local) != checksum(source):
                            raise ValueError("Move the conflicting file aside first: " + str(out))
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                temp = None
                try:
                    with archive.open(info) as source, tempfile.NamedTemporaryFile(
                            dir=out.parent, delete=False, suffix=".part") as output:
                        temp = Path(output.name)
                        shutil.copyfileobj(source, output, 1024 * 1024)
                    if out.exists():
                        raise FileExistsError(out)
                    os.replace(temp, out)
                    new += 1
                finally:
                    if temp:
                        temp.unlink(missing_ok=True)
        print(f"Restored {path.name}", flush=True)
    print(f"{len(seen)} files checked, {new} created, {len(seen) - new} already present")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        sys.exit(str(error))
