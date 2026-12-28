"""Shared 12-class scores. Report the final holdout from the package cache."""
import base64
import csv
import json
import zlib
from pathlib import Path

import numpy as np

if __package__:
    from . import evaluate_holdout as ev, tiles, sampling
    from .paths import ROOT, CHECK_DIR
else:
    import evaluate_holdout as ev, tiles, sampling
    from paths import ROOT, CHECK_DIR

OUT = ev.OUT
NAMES = list(tiles.NAMES)
SUB = [v[3:] for v in NAMES[8:]]

GROUP8 = np.array([0,1,2,3,1,4,5,6,7,7,7,7],np.int8)
LABEL8 = ["PNZ","Vessel","IT","LE","NE","BG","PAN_PNN","CT"]


def csv_rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def write(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def div(a,b):
    return float(a)/float(b) if b else None


def matrix(y,p,n=12):
    ok=y>=0
    assert np.array_equal(ok,p>=0) and p.max()<n and y.max()<n
    return np.bincount(n*y[ok].astype(np.int32)+p[ok],minlength=n*n).reshape(n,n)


def score(m):
    t=int(m[8:,8:].sum())
    pc=int(m[:,8:].sum())
    rc=int(m[8:].sum())
    v=[1,4]
    tv=int(m[v].sum())
    pv=int(m[:,v].sum())
    vt=int(m[np.ix_(v,v)].sum())
    s=m[:,8:].sum(axis=0)
    top=np.flatnonzero(s==s.max())
    winner=int(top[0])+8 if len(top)==1 else None
    outside=int(m[:8,winner].sum()) if winner is not None else None
    diag=int(m.trace()); exact=int(m[8:,8:].trace())
    return dict(tiles=int(m.sum()),accuracy12=div(diag,m.sum()),
        accuracy9=div(diag-exact+t,m.sum()),reference_ct=rc,predicted_ct=pc,
        detected_ct=t,correct_ct_subtype=exact,ct_recall=div(t,rc),ct_precision=div(t,pc),
        ct_f1=div(2*t,rc+pc),ct_exact=div(exact,rc),ct_conditional=div(exact,t),
        ct_to_vessel=div(m[8:,v].sum(),rc),vessel_to_ct=div(m[v,8:].sum(),tv),
        ct_to_pan=div(m[8:,7].sum(),rc),
        vessel_recall=div(vt,tv),vessel_precision=div(vt,pv),
        IT_to_LE=div(m[2,3],m[2].sum()),LE_to_IT=div(m[3,2],m[3].sum()),
        IT_to_CT=div(m[2,8:].sum(),m[2].sum()),LE_to_CT=div(m[3,8:].sum(),m[3].sum()),
        predicted_subtype=SUB[winner-8] if winner is not None else "undecided",
        winner_non_ct=outside,winner_non_ct_fraction=div(outside,s.max()) if winner is not None else None,
        **{"votes_"+k:int(a) for k,a in zip(SUB,s)})


def class_rows(m):
    for i,name in enumerate(NAMES):
        t=int(m[i,i]); r=int(m[i].sum()); p=int(m[:,i].sum())
        yield dict(label=name,reference=r,predicted=p,correct=t,recall=div(t,r),
                   precision=div(t,p),f1=div(2*t,r+p),iou=div(t,r+p-t))


def mean_scores(items):
    return {k:float(np.mean([r[k] for r in items if r[k] is not None]))
            for k in ("accuracy12","accuracy9","ct_recall","ct_precision","ct_f1","ct_exact",
                      "ct_conditional","ct_to_vessel","vessel_to_ct","ct_to_pan","vessel_recall","vessel_precision",
                      "IT_to_LE","LE_to_IT","IT_to_CT","LE_to_CT") if any(r[k] is not None for r in items)}


def calculate():
    if __package__:
        from . import review_evaluate as rv
    else:
        import review_evaluate as rv
    rows = ev.cohort()
    rv.OUT = OUT / "summary"
    scores = rv.Scores(rows,{r["image_id"]:"LOPO" for r in rows})
    for run in rv.RUNS:
        meta = rv.configuration(run)
        for r in rows:
            ref = tiles.read_labels(r)
            scores.add(run,r,ref,rv.archived(run,r,meta["weights"],ref))
    scores.publish()


if __name__=="__main__":
    calculate()
