"""Score archived results by default. Request fresh GPU inference explicitly."""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
import time

import numpy as np

if __package__:
    from . import cohort as v, review_evaluate as rv, paths, archive, sampling, tiles
else:
    import cohort as v, review_evaluate as rv, paths, archive, sampling, tiles


SOURCE = paths.FINAL_SELECTION
BASE = paths.WORK
OUT = BASE / "main"
RUNS = list(rv.RUNS)
NEW = [run for run in RUNS if run != v.RUN]
qc = v.extra_qc


def read(path):
    return json.loads(path.read_text("utf8"))


@contextmanager
def exclusive(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def cohort():
    manifest = v.manifest()
    roles = {r["image_id"]: r["split"] for r in manifest}
    # The tile cache key uses the original physical row, including its storage split.
    rows = []
    for entry in sorted(manifest, key=lambda r: (r["split"] != "LOPO", int(r["patient"][1:]),
                                                  r["block"], int(r["section"]))):
        rows.append(tiles.physical(entry))
    return rows, roles


def verify(rows, roles, metas, *, archived=False):
    """Recount the persisted arrays independently of the reporting accumulator."""
    detail = qc.rows(OUT / "slides.csv")
    summary = qc.rows(OUT / "summary.csv")
    conf = qc.rows(OUT / "confusion.csv")
    participants = qc.rows(OUT / "patients.csv")
    classes = qc.rows(OUT / "classes.csv")
    data = {(r["run"], r["image_id"], r["stage"]): r for r in detail}
    if (len(data) != len(detail) or len(detail) != len(rows)*len(metas)*2
            or len(summary) != len(metas)*4 or len(conf) != len(classes)
            or len(classes) != len(summary)*12 or len(participants) != len(metas)*40):
        raise ValueError("统计表行数不完整")
    identities = {r["image_id"]: {k: r[k] for k in ("section", "ordinal", "total", "specimen")}
                  for r in rows}
    for run, meta in metas.items():
        totals = {(g, stage): np.zeros((12, 12), np.int64)
                  for g in ("LOPO", "rawdata") for stage in rv.KEYS}
        for r in rows:
            i = r["image_id"]
            ref = tiles.read_labels(r)
            stamp = meta["weights"] + ":" + sampling.sha(tiles.index_path(r))
            preds = rv.archived(run,r,meta["weights"],ref) if archived else rv.cached(rv.file_for(run, r), stamp, ref)
            if preds is None:
                raise ValueError("整片缓存不完整 " + run + " " + i)
            ok = ref >= 0
            for stage, pred in zip(rv.KEYS, preds, strict=True):
                item = data[run, i, stage]
                if (item["split"] != roles[i] or item["patient"] != r["patient"]
                        or item["block"] != r["block"] or int(item["tiles"]) != int(ok.sum())
                        or not np.isclose(float(item["accuracy12"]), (pred[ok] == ref[ok]).mean())):
                    raise ValueError("逐片复核不符 " + run + " " + i)
                np.add.at(totals[roles[i], stage], (ref[ok], pred[ok]), 1)
        for (g, stage), m in totals.items():
            def pick(records):
                return [a for a in records if (a["run"], a["split"], a["stage"]) == (run, g, stage)]
            item, = pick(summary)
            matrix = pick(conf)
            if (int(item["slides"]) != Counter(roles.values())[g] or int(item["tiles"]) != m.sum()
                    or not np.isclose(float(item["accuracy12"]), m.trace()/m.sum())
                    or [a["reference"] for a in matrix] != list(tiles.NAMES)
                    or not np.array_equal(m, [[int(a[k]) for k in tiles.NAMES] for a in matrix])):
                raise ValueError("汇总复算不符 " + run + " " + g + " " + stage)
            if archived:
                group = "Development" if g=="rawdata" else "Holdout"
                code, = [r["prefix"] for r in qc.rows(paths.RESULTS/"models.csv") if r["run"]==run]
                archived_stage = "pool" if stage=="pooled_12" else "raw"
                reference, = [r for r in qc.rows(paths.RESULTS/group/"Statistics"/"S05_overall_12.csv")
                              if r["model"]==code and r["stage"]==archived_stage]
                if int(reference["correct"])!=m.trace() or int(reference["tiles"])!=m.sum():
                    raise ValueError("Archive result mismatch "+run+" "+g+" "+stage)
    for name, records in (("slides", detail), ("summary", summary), ("patients", participants),
                          ("classes", classes), ("confusion", conf)):
        for r in records:
            r["review_scope"] = ("exploratory_post_selection" if r["split"] == "LOPO"
                                 else "development_including_training_tiles")
            if name == "slides":
                r.update(identities[r["image_id"]])
        rv.write(name + ".csv", records)


def evaluate(infer=False, trained=False):
    global OUT
    v.selection()
    rows, roles = cohort()
    if trained:
        infer = True
    mode = "retrained" if trained else "inference" if infer else "main"
    OUT = rv.OUT = paths.WORK / mode
    rv.TRAIN = v.OUT if trained else paths.MODELS
    OUT.mkdir(parents=True,exist_ok=True)
    metas = {run: rv.configuration(run, v.INDEX) for run in RUNS}
    if not trained and metas != archive.protocol()["models"]:
        raise ValueError("Model registry changed")
    for run, meta in metas.items():
        cfg=meta["config"]
        history=qc.rows(rv.TRAIN/run/"history.csv")
        best=max(history[cfg["frozen"]:],key=lambda r:float(r["valid_accuracy"]))
        if (len(history)!=cfg["frozen"]+cfg["full"] or int(best["epoch"])!=meta["best_epoch"]
                or float(best["valid_accuracy"])!=meta["best_valid_accuracy"]):
            raise ValueError("Training log mismatch "+run)
    if infer:
        rv.evaluate(RUNS,rows=rows,roles=roles,index_file=v.INDEX,model_info=metas)
    else:
        scores=rv.Scores(rows,roles)
        for r in rows:
            ref=tiles.read_labels(r)
            for run,meta in metas.items():
                scores.add(run,r,ref,rv.archived(run,r,meta["weights"],ref))
        scores.publish()
    protocol=dict(models=metas,rows=[r["image_id"] for r in rows],role_by_image=roles,mode=mode,
                  manifest_sha256=sampling.sha(paths.SAMPLES_FILE),splits=dict(Counter(roles.values())),
                  report="Development includes sampled tiles. Same-source exploratory holdout after review.")
    rv.save(OUT/"protocol.json",json.dumps(protocol,indent=2))
    verify(rows,roles,metas,archived=not infer)
    rv.log("complete",complete=RUNS,slides=len(rows),verified=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--infer",action="store_true",help="Run CUDA inference using the published models")
    parser.add_argument("--trained",action="store_true",help="Use the six new runs in the training output")
    args=parser.parse_args()
    BASE.mkdir(parents=True,exist_ok=True)
    with exclusive(BASE/"evaluation.lock"):
        evaluate(args.infer,args.trained)


if __name__=="__main__":
    main()
