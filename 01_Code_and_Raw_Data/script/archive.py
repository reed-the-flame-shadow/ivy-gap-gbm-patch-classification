"""Validate ties between the submitted grid files and historical prediction headers."""
import csv
from functools import lru_cache
import json

if __package__:
    from . import paths, sampling, tiles
else:
    import paths, sampling, tiles

S12 = paths.SUPPLEMENT / "Data_S12_Training_strategies"


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


@lru_cache(maxsize=1)
def grids():
    table = paths.SAMPLES_FILE.with_name("cache_index.csv")
    if sampling.sha(table) != "56db70d101a8278d41ba99a84dd7e1c5f27bdfe92e68efeeaf2dfb2be35a6a92":
        raise ValueError("Grid mapping changed")
    return {r["image_id"]:r for r in records(table)}


def stamp(row):
    # Packaging rewrote only paths in the grid key. Check both digests AND
    # compare all labels and excluded positions in review_evaluate.cached.
    info = grids()[row["image_id"]]
    if sampling.sha(tiles.index_path(row)) != info["package_grid_sha256"]:
        raise ValueError("Changed grid "+row["image_id"])
    return info["original_grid_sha256"]


def prediction(run, row):
    folder = "S12" if run in ("head_only","full_from_start") else "predictions"
    return paths.RESULTS / row["split"].split("/")[0] / row["patient"] / folder / run / (row["image_id"]+".npz")


def control_paths():
    expected = {r["strategy"]:r for r in records(S12 / "09_validation_checkpoints.csv")}
    models = {}
    for row in records(paths.MODELS / "S12" / "models.csv"):
        name = row["strategy"]
        f = paths.MODELS / row["file"]
        epoch = int(row["checkpoint_epoch"])
        if (epoch != int(expected[name]["checkpoint_epoch"]) or
                row["weights_sha256"] != expected[name]["weights_sha256"] or
                sampling.sha(f) != row["weights_sha256"]):
            raise ValueError("Changed S12 weights "+name)
        models[name] = (epoch, f)
    if set(models) != {"head_only","full_from_start","two_stage"}:
        raise ValueError("Incomplete S12 registry")
    return models


def protocol():
    sampling.experiment_source()
    p = json.loads((paths.RESULTS / "protocol.json").read_text(encoding="utf-8-sig"))
    roles = {r["image_id"]:r["split"] for r in records(paths.SAMPLES_FILE)}
    if p["role_by_image"] != roles or set(p["rows"]) != set(roles) or set(roles) != set(grids()):
        raise ValueError("Packaged manifest differs from the archived image IDs or groups")
    return p


def check_package():
    """Read-only smoke test. No training, image decoding or model inference."""
    import numpy as np
    if __package__:
        from . import review_evaluate as rv
    else:
        import review_evaluate as rv
    meta = protocol()
    rows = tiles.samples()
    dev, _, _ = sampling.load()
    if len(rows)!=93 or len(dev)!=75 or set(meta["models"])!=set(rv.RUNS):
        raise ValueError("Incomplete cohort or models")
    models = {r:rv.configuration(r) for r in rv.RUNS}
    if models != meta["models"]:
        raise ValueError("Weights or training configurations differ from the archived protocol")
    controls = control_paths()
    if controls["two_stage"][1] != paths.MODELS/"resnet101_20000"/"best.pt":
        raise ValueError("Wrong baseline model")
    sections = {r["image_id"]:r for r in records(paths.RESULTS/"metadata.csv")}
    counts = {"Development":0,"Holdout":0}
    caches = 0
    for r in rows:
        ident = r["image_id"]
        group = r["split"].split("/")[0]
        counts[group] += 1
        info = sections[ident]
        if info["group"]!=group or info["patient"]!=r["patient"] or not (paths.RESULTS/info["file"]).is_file():
            raise ValueError("Wrong CSV entry "+ident)
        for k in ("he","anno"):
            im = (paths.ROOT/r[k]).resolve()
            if not im.is_file() or im != (paths.RESULTS/info[k]).resolve():
                raise ValueError("Image mismatch "+ident)
        stamp(r)
        ref = tiles.read_labels(r)
        if int(np.count_nonzero(ref>=0))!=int(info["eligible"]):
            raise ValueError("Wrong eligible count "+ident)
        runs = rv.RUNS + (["head_only","full_from_start"] if group=="Holdout" else [])
        for name in runs:
            if not prediction(name,r).is_file():
                raise FileNotFoundError(prediction(name,r))
            caches += 1
    if counts!={"Development":75,"Holdout":18} or caches!=594:
        raise ValueError("Prediction coverage changed")
    print("OK: 93 sections, 186 images and masks, 93 grids, 6 main checkpoints, 2 S12 controls, 594 cache paths.")


if __name__=="__main__":
    check_package()
