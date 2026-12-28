"""Check tile identities and counts against the saved index and run records. No writes."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SIZES = (5000, 10000, 20000)
LABELS = ("PNZ", "HBV", "IT", "LE", "MVP", "NE", "BG", "PAN_PNN",
          "CT_Classical", "CT_Mesenchymal", "CT_Neural", "CT_Proneural")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


index = ROOT / "indices.npz"
digest = hashlib.sha256(index.read_bytes()).hexdigest()
for n in SIZES:
    for arch in (18, 101):
        run = f"resnet{arch}_{n}"
        folder = ROOT / "runs" / run
        cfg = read_json(folder / "config.json")
        done = read_json(folder / "complete.json")
        require(done["run"] == run and (cfg["arch"], cfg["per_class"]) == (arch, n), run)
        for record in (cfg, done):
            require(record["indices_sha256"] == digest, f"Index mismatch in {run}")
            require((record["n_train"], record["n_valid"]) == (12*n, 12000), run)

with np.load(index, allow_pickle=False) as z:
    slides, numbers, images = z["slides"], z["numbers"], z["image_ids"]
require(slides.shape == numbers.shape == (12, 21000), "Unexpected index dimensions")
require(len(images) == len(set(images)) == 75 and slides.max() < len(images), "Bad slide IDs")
image_ids = images[slides]
print("All six run records match the index SHA-256", digest)
print("Training/class   Training   Validation   Shared tiles   Shared sections")
for n in SIZES:
    def ids(selection):
        return set(zip(image_ids[:, selection].ravel(), numbers[:, selection].ravel()))
    train, valid = ids(slice(0, n)), ids(slice(20000, 21000))
    overlap = train & valid
    common = set(i for i, _ in train) & set(i for i, _ in valid)
    print(f"{n:14} {len(train):10} {len(valid):12} {len(overlap):14} {len(common):17}")
    require(len(train) == 12*n and len(valid) == 12000 and not overlap, "Duplicate or shared tile")
del train, valid

seen = np.zeros(slides.shape, dtype=bool)
sections = {}
with (ROOT / "tile_ids.csv").open(encoding="utf-8", newline="") as fp:
    for line, row in enumerate(csv.DictReader(fp), 2):
        err = f"CSV mismatch at line {line}"
        k = LABELS.index(row["class"])
        j = int(row["index_column_1based"]) - 1
        require(0 <= j < 21000 and not seen[k, j], err)
        seen[k, j] = True
        im, tile = int(image_ids[k, j]), int(numbers[k, j])
        require((int(row["image_id"]), int(row["tile_number"])) == (im, tile), err)
        require(row["tile_id"] == f"{im}_{tile}", err)
        w, h = int(row["width_px"]), int(row["height_px"])
        section = (row["patient"], row["sub_block"], row["section"], w, h)
        require(sections.setdefault(im, section) == section, err)
        x, y = divmod(tile - 1, h // 45)
        require(0 <= x < w // 45 and (int(row["x_px"]), int(row["y_px"])) == (45*x, 45*y), err)
        for n in SIZES:
            require(int(row[f"train_{n}"]) == int(j < n), err)
        require(int(row["internal_validation"]) == int(j >= 20000), err)
require(seen.all(), "Incomplete CSV")
print(f"All {seen.size:,} rows verified. Each image has a fixed 45 x 45 grid with stride 45.")
print("Distinct positions on this grid share no source pixels within an image.")
print("Training and internal validation share development sections and patients.")
