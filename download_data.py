"""Restore Ivy GAP inputs from their public sources or verify local copies. Python 3.11+."""
import argparse
import csv
import hashlib
import io
from http.client import HTTPException
import os
import shutil
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
SOURCES = HERE / "image_sources.csv"
SOURCE_HASH = "0d18dc48e5a196f720fcf5fadf0852aa54886a2766ffd046def35675d2c5e874"
CODE = Path("01_Code_and_Raw_Data")
TABLES = {
    "tumor_details.csv": (20, 1407, "29efbc1e26f2dd607b7ec621be235f9a2cd6847b75e55743ac6ea0c613b8b807"),
    "sub_block_details.csv": (92, 23962, "97aa22f5f11ca3ed37d6aeeff60ae6c97836f891bb0aef5a7e2ca1e4321e3d1a"),
    "gene_expression_details.csv": (1838, 500496, "8d7d8363af15d06c98e9e90789e652c8aed7b83dd74ca87fa4a48864335e8a9c"),
    "rna_seq_samples_details.csv": (18, 6503, "558f78c153d4c4c40fde7d88e5169b3cd4ad9d3b83791e2d09bf81f1db7ec153"),
}
WEIGHTS = {
    "resnet18-f37072fd.pth": (46830571, "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"),
    "resnet101-63fe2227.pth": (178793939, "63fe2227b86e8f1f2063f43a75c84d195911b6a0eace650907dd3dc62dd49a0a"),
}


@dataclass(frozen=True)
class File:
    path: Path
    url: str
    size: int
    sha: str
    table: bool = False
    reuse: Path | None = None


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def roster():
    # A text-mode Git checkout can change line endings on some systems.
    raw = SOURCES.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(raw).hexdigest() != SOURCE_HASH:
        raise ValueError("image_sources.csv differs from the published manifest")
    rows = list(csv.DictReader(io.StringIO(raw.decode("utf8"))))
    if (Counter(r["group"] for r in rows) != {"Development": 75, "Holdout": 18}
            or len({r["image_id"] for r in rows}) != 93
            or len({r["block"] for r in rows}) != 92):
        raise ValueError("Unexpected cohort or section count")
    return rows


def inputs(rows, group, image_id):
    if group in ("all", "images"):
        for row in rows:
            if image_id and row["image_id"] != image_id:
                continue
            for kind in ("he", "anno"):
                url = row[kind + "_url"]
                if urlsplit(url).hostname != "api.brain-map.org":
                    raise ValueError("Unexpected image source")
                yield File(CODE / row[kind], url, int(row[kind + "_bytes"]), row[kind + "_sha256"])
    if group in ("all", "tables"):
        for name, (_, size, digest) in TABLES.items():
            yield File(CODE / "data/IVG data" / name,
                       "https://glioblastoma.alleninstitute.org/api/v2/gbm/" + name,
                       size, digest, table=True)
    if group in ("all", "weights"):
        for name, (size, digest) in WEIGHTS.items():
            url = "https://download.pytorch.org/models/" + name
            rel = CODE / "data/weights" / name
            yield File(rel, url, size, digest)
            if name.startswith("resnet101"):
                yield File(CODE / "experiments/m5_5_r101_20k/data/weights" / name,
                           url, size, digest, reuse=rel)


def subset_table(payload, name, rows):
    """Recreate the exact study subset while preserving source order and cell text."""
    blocks = {r["block"] for r in rows}
    tumors = {block.rsplit("-", 1)[0] for block in blocks}
    key, allowed = ("tumor_name", tumors) if name == "tumor_details.csv" else ("sub_block_name", blocks)
    reader = csv.DictReader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    if key not in (reader.fieldnames or []):
        raise ValueError(f"Missing {key} in {name}. Check the official source")
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=reader.fieldnames, lineterminator="\r\n")
    writer.writeheader()
    count = 0
    for row in reader:
        if row[key] in allowed:
            writer.writerow(row)
            count += 1
    if count != TABLES[name][0]:
        raise ValueError(f"Study subset changed in {name} ({count} rows)")
    return output.getvalue().encode("utf-8-sig")


def receive(item, rows, stream, timeout):
    request = Request(item.url, headers={"User-Agent": "IvyGAP-reproducibility/1.0",
                                         "Accept-Encoding": "identity"})
    with urlopen(request, timeout=timeout) as response:
        if response.status != 200 or urlsplit(response.url).scheme != "https":
            raise ValueError("Expected a complete HTTPS response")
        if response.headers.get_content_type() == "text/html":
            raise ValueError("The source returned an HTML page")
        if item.table:
            limit = 32 * 1024**2
            content = response.read(limit + 1)
            if len(content) > limit:
                raise ValueError("Unexpected table size")
            stream.write(subset_table(content, item.path.name, rows))
        else:
            while chunk := response.read(1024**2):
                if stream.tell() + len(chunk) > item.size:
                    raise ValueError("Remote file exceeds the recorded size")
                stream.write(chunk)
                if stream.tell() % (8 * 1024**2) == 0 and stream.tell() < item.size:
                    print(f"  {item.path.name} {stream.tell() / 1024**2:.0f}/{item.size / 1024**2:.1f} MiB", flush=True)


def valid(path, item):
    return path.is_file() and path.stat().st_size == item.size and sha256(path) == item.sha


def target(root, relative):
    p = root / relative
    if (relative.is_absolute() or ".." in relative.parts or p.is_symlink()
            or p.resolve() != p or not p.resolve().is_relative_to(root)):
        raise ValueError("Unsafe destination: " + str(relative))
    return p


def restore(item, rows, root, args):
    dst = target(root, item.path)
    if dst.exists():
        if valid(dst, item):
            return "verified"
        raise ValueError("Existing file failed size or SHA-256. Move it aside before retrying")
    if args.verify_only:
        raise FileNotFoundError("Missing")
    dst.parent.mkdir(parents=True, exist_ok=True)
    source = target(root, item.reuse) if item.reuse else None
    if source and not valid(source, item):
        raise ValueError("Main ResNet-101 initialization file missing or invalid")
    for attempt in range(1, args.attempts + 1):
        temp = None
        try:
            with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".part", delete=False) as stream:
                temp = Path(stream.name)
                if source:
                    with source.open("rb") as original:
                        shutil.copyfileobj(original, stream)
                else:
                    print(f"  Fetching {item.path.name} (attempt {attempt}/{args.attempts})", flush=True)
                    receive(item, rows, stream, args.timeout)
            if not valid(temp, item):
                raise ValueError("Source failed size or SHA-256 verification")
            if dst.exists():
                raise FileExistsError("Destination appeared during download")
            os.replace(temp, dst)
            return "copied" if source else "downloaded"
        except (OSError, ValueError, csv.Error, EOFError, HTTPException) as error:
            if source or attempt == args.attempts:
                raise
            print(f"  Retry {attempt}/{args.attempts - 1}: {error}", file=sys.stderr, flush=True)
            time.sleep(min(2 ** attempt, 20))
        finally:
            if temp:
                temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("images", "tables", "weights", "all"), default="all")
    parser.add_argument("--image-id", help="Retrieve one H&E/mask pair from image_sources.csv")
    parser.add_argument("--verify-only", "--check", action="store_true", help="Offline. Never create files.")
    parser.add_argument("--root", type=Path, default=HERE, help="Project root containing 01_Code_and_Raw_Data")
    parser.add_argument("--timeout", type=int, default=300, help="Socket timeout in seconds")
    parser.add_argument("--attempts", type=int, default=3, help="Total attempts per file")
    args = parser.parse_args()
    if args.attempts < 1 or args.timeout < 1:
        parser.error("Timeout and attempts must be positive")
    rows = roster()
    if args.image_id:
        if args.group not in ("images", "all") or not any(r["image_id"] == args.image_id for r in rows):
            parser.error("Select an image_id listed in image_sources.csv and the images group")
        args.group = "images"
    root = args.root.expanduser().resolve()
    jobs = list(inputs(rows, args.group, args.image_id))
    counts = Counter()
    print(f"{len(jobs)} files under {root}", flush=True)
    for n, item in enumerate(jobs, 1):
        try:
            result = restore(item, rows, root, args)
        except (OSError, ValueError, csv.Error, EOFError, HTTPException) as error:
            result = "failed"
            print(f"{item.url} | {error}", file=sys.stderr)
        counts[result] += 1
        print(f"[{n}/{len(jobs)}] {result} {item.path.as_posix()}", flush=True)
    print("Summary:", dict(counts))
    return int(counts["failed"] > 0)


if __name__ == "__main__":
    sys.exit(main())
