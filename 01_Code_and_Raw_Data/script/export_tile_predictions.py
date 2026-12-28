"""Export the final cohort with one metadata row per file and a shared mask color table.

Join a detail file to metadata.csv by its relative path (file). The Table S3 key
is image_id + "_" + tile_number. Join mask_code to mask_palette.csv for the
original center RGB and region. No inference or pooling is performed here.
"""
import argparse
import os
import csv
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

if __package__:
    from . import eval_remaining as er, tiles, sampling, paths, archive
    from .paths import ROOT
else:
    import eval_remaining as er, tiles, sampling, paths, archive
    from paths import ROOT

MODE = os.environ.get("IVY_EXPORT_SOURCE","archive")
if MODE not in ("archive","inference","retrained"):
    raise ValueError("Invalid export mode")
BASE = paths.WORK / ("Tile_predictions" if MODE=="archive" else MODE+"/Tile_predictions")
EVALUATION = paths.WORK / MODE
SIZES = (5000, 10000, 20000)
MODELS = {f"resnet{a}_{n}": f"R{a}_{n//1000}k" for a in (18, 101) for n in SIZES}
STAGES = {"pooled_12": "pool", "raw_12": "raw"}
LABELS = np.array(tiles.NAMES, dtype=object)


def require(test, message):
    if not test:
        raise ValueError(message)


@lru_cache(maxsize=1)
def inputs():
    protocol = archive.protocol() if MODE=="archive" else er.read(EVALUATION / "protocol.json")
    models = protocol["models"]
    require(set(models) == set(MODELS) and tiles.SIZE == 45, "Unexpected protocol")
    if MODE!="archive":
        require(protocol["manifest_sha256"] == sampling.sha(er.SOURCE/"samples.csv"), "Manifest changed")
    digest = sampling.sha(er.v.INDEX)
    require(all(m["config"]["indices_sha256"] == digest for m in models.values()), "Index changed")
    s3 = paths.SUPPLEMENT / "Data_S3_Tile_IDs" / "indices.npz"
    require(sampling.sha(s3) == digest, "Table S3 index mismatch")
    with np.load(er.v.INDEX, allow_pickle=False) as f:
        images = f["image_ids"][f["slides"]]
        nums = f["numbers"].astype(np.int64)
    require(images.shape == nums.shape == (12, 21000), "Unexpected sampling design")
    qc = {q["image_id"]: q for q in er.qc.rows(er.SOURCE/"qc.csv")}
    if MODE=="archive":
        runs = {v:k for k,v in MODELS.items()}
        stages = {v:k for k,v in STAGES.items()}
        scores = []
        for group,split in (("Development","rawdata"),("Holdout","LOPO")):
            for r in er.qc.rows(paths.RESULTS/group/"Statistics"/"S11_section_metrics.csv"):
                scores.append(dict(r,split=split,run=runs[r["model"]],stage=stages[r["stage"]],accuracy12=r["accuracy"]))
    else:
        scores = er.qc.rows(EVALUATION/"slides.csv")
    by_id = {(d["run"], d["stage"], d["image_id"]): d for d in scores}
    require(len(by_id) == len(scores) == len(qc)*12, "Duplicate or missing slide scores")
    return models, images, nums, qc, by_id


def mask_colors(r):
    ref, reject = tiles._load(r)
    anno = tiles._read(r, "anno")
    require(np.array_equal(tiles._reference(anno, r["ct_subtypes"]), ref), "Mask mismatch "+r["sample"])
    h, w = ref.shape
    bgr = anno[22:h*45:45, 22:w*45:45].transpose(1, 0, 2).reshape(-1, 3).astype(np.uint32)
    del anno
    colors, rev = np.unique((bgr[:, 2] << 16) | (bgr[:, 1] << 8) | bgr[:, 0], return_inverse=True)
    colors = [f"#{c:06X}" for c in colors]
    labels = ref.copy()
    labels[reject] = -2
    return ref.T.ravel(), labels, colors, rev


def palette_for(rows, qc):
    """Distinguish source colors even when they share an evaluation label."""
    colors = {}
    for (b, g, red), index in (tiles.PALETTE | {tiles.CT_COLOR: 8}).items():
        region = tiles.NAMES[index] if index < 8 else "CT"
        colors.setdefault(region, set()).add(f"#{red:02X}{g:02X}{b:02X}")
    for r in rows:
        if int(qc[r["image_id"]]["unmatched"]):
            ref, _, keys, inv = mask_colors(r)
            colors.setdefault("Unmatched", set()).update(keys[i] for i in np.unique(inv[ref < 0]))
    palette = {}
    for region, rgbs in colors.items():
        for number, rgb in enumerate(sorted(rgbs), 1):
            code = region if len(rgbs) == 1 else f"{region}_{number}"
            require(rgb not in palette, "Ambiguous mask color "+rgb)
            palette[rgb] = dict(mask_code=code, mask_region=region, mask_rgb=rgb)
    require(len({p["mask_code"] for p in palette.values()}) == len(palette), "Duplicate mask code")
    return palette


def write_verified(path, cols, n):
    """Write a complete grid. Read back every field as text, including empty predictions."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(cols)
        parts = (a.tolist() for a in cols.values())
        out.writerows(zip(*parts, strict=True))
    data = pd.read_csv(tmp, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    require(len(data) == n and list(data) == list(cols), "CSV layout "+path.name)
    for key, col in cols.items():
        expected = col if col.dtype == object else col.astype(str).astype(object)
        require((data[key].to_numpy() == expected).all(), f"{path.name} field {key}")
    tmp.replace(path)
    return sampling.sha(path)


def export_one(args):
    r, split, palette, dest = args
    models, images, nums, qc, scores = inputs()
    ident, patient = r["image_id"], r["patient"]
    dev = split == "rawdata"
    group = "Development" if dev else "Holdout"
    ref, labels, colors, inv = mask_colors(r)
    codes = np.array([palette[color]["mask_code"] for color in colors], dtype=object)[inv]
    h, w = labels.shape
    flat = labels.T.ravel()
    valid = flat >= 0
    n = len(flat)
    eligible = int(valid.sum())
    counts = dict(total=n, unmatched=int((ref < 0).sum()), legacy=int((flat == -2).sum()),
                  run_excluded=n-eligible, run_eligible=eligible)
    require(all(int(qc[ident][k]) == v for k, v in counts.items()), "QC mismatch "+ident)
    number = np.arange(n, dtype=np.int32)
    x, y = np.divmod(number, h)
    cols = dict(tile_number=number+1, grid_x=x, grid_y=y, x_px=x*45, y_px=y*45,
                center_x_px=x*45+22, center_y_px=y*45+22, mask_code=codes,
                reference_12=np.where(ref < 0, "", LABELS[ref]),
                qc_status=np.where(valid, "eligible", np.where(ref < 0, "unmatched", "five_point_excluded")).astype(object))
    c, k = np.where(images == int(ident))
    loc = nums[c, k] - 1
    require((dev or not len(loc)) and len(np.unique(loc)) == len(loc) and
            ((loc >= 0) & (loc < n)).all() and np.array_equal(flat[loc], c), "Sampling mismatch "+ident)
    roles = {}
    meta = dict(file=f'{group}/{patient}/{r["sample"]}.csv', patient=patient, sub_block=r["block"],
                section=r["section"], image_id=ident, group=group, ct_subtype=r["ct_subtypes"],
                specimen_id=r["specimen"], dataset_id=r["dataset"], mask_palette="mask_palette.csv",
                grid_width=w, grid_height=h, tiles=n, five_point_excluded=counts["legacy"],
                unmatched=counts["unmatched"], eligible=eligible, validation=int((k >= 20000).sum()))
    for size in SIZES:
        role = np.full(n, "unsampled" if dev else "holdout", dtype=object)
        role[~valid] = "excluded"
        role[loc[k < size]] = "train"
        role[loc[k >= 20000]] = "validation"
        roles[f"role_{size//1000}k"] = role
        meta[f"train_{size//1000}k"] = int((k < size).sum())
    digest = sampling.sha(tiles.index_path(r))
    pred = {}
    for run, code in MODELS.items():
        stamp = models[run]["weights"] + ":" + digest
        block = (er.rv.archived(run,r,models[run]["weights"],labels) if MODE=="archive" else
                 er.rv.cached(EVALUATION/run/"predictions"/(ident+".npz"), stamp, labels))
        require(block is not None, "Missing or stale prediction "+run+"/"+ident)
        pred[run] = dict(zip(er.rv.KEYS, block, strict=True))
    for stage, suffix in STAGES.items():
        if suffix == "raw":
            cols.update(roles)
        for run, code in MODELS.items():
            name = code + "_" + suffix
            a = pred[run][stage].T.ravel()
            match = (a == ref) & valid
            prev = scores[run, stage, ident]
            require(prev["split"] == split and prev["patient"] == patient and
                    int(prev["tiles"]) == eligible and
                    int(match.sum()) == round(float(prev["accuracy12"]) * eligible),
                    "Score mismatch "+ident+"/"+name)
            cols[name] = np.where(valid, LABELS[np.where(valid, a, 0)], "")
            cols[name + "_ok"] = np.array(["", "0", "1"], dtype=object)[valid.astype(np.int8)+match]
    path = dest / meta["file"]
    require(path.resolve().is_relative_to(dest.resolve()), "Invalid path")
    meta["sha256"] = write_verified(path, cols, n)
    for key in ("width", "height", "um_per_px", "ordinal", "total",
                "page", "he_url", "anno_url", "he", "anno", "he_sha256", "anno_sha256"):
        meta[key] = r[key]
    for k in ("he","anno"):
        image = (ROOT / r[k]).resolve()
        # A Windows drive cannot be reached by a relative path from another drive.
        meta[k] = (image.as_posix() if image.anchor.lower() != dest.resolve().anchor.lower()
                   else os.path.relpath(image,dest).replace(os.sep,"/"))
    return meta


def table(path, rows):
    tmp = path.with_suffix(".csv.part")
    with tmp.open("w", encoding="utf-8-sig", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def export_all(workers, dest=BASE):
    rows, roles = er.cohort()
    models, images, _, qc, _ = inputs()
    require({int(i) for i, s in roles.items() if s == "rawdata"} == set(np.unique(images))
            and set(qc) == set(roles), "Cohort mismatch")
    rows.sort(key=lambda r: (roles[r["image_id"]] != "rawdata", int(r["patient"][1:]),
                             r["block"], int(r["section"]), int(r["image_id"])))
    require(len({r["sample"] for r in rows}) == len(rows), "Duplicate file name")
    palette = palette_for(rows, qc)
    dest.mkdir(parents=True, exist_ok=True)
    for patient in {r["patient"] for r in rows}:
        require(patient.startswith("W") and patient[1:].isdigit(), "Invalid patient folder")
    records = []
    jobs = [(r, roles[r["image_id"]], palette, dest) for r in rows]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for j, s in enumerate(pool.map(export_one, jobs), 1):
            records.append(s)
            print(f'{j}/{len(rows)} {s["file"]} {s["eligible"]}/{s["tiles"]}', flush=True)
    totals = {k: sum(r[k] for r in records) for k in
              ("tiles", "eligible", "five_point_excluded", "unmatched", "train_5k", "train_10k", "train_20k", "validation")}
    require([totals[k] for k in ("train_5k", "train_10k", "train_20k", "validation")] ==
            [60000, 120000, 240000, 12000], "Sampling totals")
    table(dest/"metadata.csv", records)
    table(dest/"mask_palette.csv", list(palette.values()))
    table(dest/"models.csv", [
        dict(prefix=code, run=run, per_class=m["config"]["per_class"], epoch=m["best_epoch"],
             weights_sha256=m["weights"], indices_sha256=m["config"]["indices_sha256"])
        for run, code in MODELS.items() for m in [models[run]]])
    print(totals)


def package(dest=BASE):
    records = er.qc.rows(dest/"metadata.csv")
    require({r["image_id"] for r in records} == set(er.cohort()[1]) and len(records) == len(er.cohort()[1]),
            "Incomplete export")
    require(len({r["file"] for r in records}) == len(records), "Duplicate metadata path")
    files = [dest/name for name in ("metadata.csv", "mask_palette.csv", "models.csv")]
    for r in records:
        path = dest/r["file"]
        require(path.resolve().is_relative_to(dest.resolve()) and sampling.sha(path) == r["sha256"], "File changed")
        files.append(path)
    archive = dest.with_suffix(".zip")
    tmp = archive.with_suffix(".zip.part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=4) as z:
        for p in files:
            z.write(p, p.relative_to(dest.parent).as_posix())
    with ZipFile(tmp) as z:
        require(len(z.namelist()) == len(files) and z.testzip() is None, "Archive validation failed")
    tmp.replace(archive)
    print(len(files), "files", sum(p.stat().st_size for p in files), "bytes, zip", archive.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--source",choices=("archive","inference","retrained"),default=MODE)
    parser.add_argument("--package", action="store_true", help="Package the newly generated CSV files")
    args = parser.parse_args()
    MODE = os.environ["IVY_EXPORT_SOURCE"] = args.source
    EVALUATION = paths.WORK / MODE
    dest = (paths.WORK if MODE=="archive" else EVALUATION) / "Tile_predictions"
    if args.package:
        package(dest)
    else:
        export_all(args.workers,dest)
