"""Export the final holdout maps separately without replacing the offline viewer."""
from pathlib import Path
import base64
import gzip
import json
import numpy as np

if __package__:
    from . import evaluate_holdout as ev, tiles, sampling
    from .paths import CHECK_DIR
else:
    import evaluate_holdout as ev, tiles, sampling
    from paths import CHECK_DIR

def entry(r, path, ref, stamp):
    entries, maps = {}, {}
    with np.load(path, allow_pickle=False) as z:
        assert str(z["source"])==stamp and np.array_equal(ref,z["labels"])
        keep=ref>=0
        for key in ("pooled_12","raw_12"):
            a=z[key]
            assert a.shape==ref.shape and (a<12).all() and np.array_equal(a>=0,keep)
            m=np.bincount(ref[keep].astype(np.int32)*12+a[keep],minlength=144).reshape(12,12)
            counts=np.stack((m.sum(1),m.sum(0),m.diagonal()),axis=1)
            entries[key]=dict(classes=12,marked=int(m.sum()),valid=int(m.sum()),correct=int(m.trace()),
                              counts=counts.tolist(),detected=int(m[8:,8:].sum()),
                              exact=int(m[8:,8:].trace()),ct=int(m[8:].sum()),predicted=int(m[:,8:].sum()))
            maps[key]=base64.b64encode(gzip.compress(np.where(keep,a,-1).astype('int8').tobytes(),compresslevel=4,mtime=0)).decode()
    return dict(block=r['block'],file=path.name,entries=entries,maps=maps)

def build():
    if __package__:
        from . import archive, review_evaluate as rv
    else:
        import archive, review_evaluate as rv
    meta=rv.configuration(ev.RUN)
    items={}
    for r in ev.cohort():
        path=archive.prediction(ev.RUN,r)
        stamp=meta['weights']+":"+archive.stamp(r)
        items[r["image_id"]]=entry(r,path,tiles.read_labels(r),stamp)
    rv.save(ev.OUT / "maps.json",json.dumps(items,separators=(",",":")))


if __name__=="__main__":
    build()
