"""QC flags for the selected sections and CSV helpers."""
import base64, gzip, csv, json
from pathlib import Path
import cv2
import numpy as np

if __package__:
    from . import tiles, sampling
    from .paths import WORK
else:
    import tiles,sampling
    from paths import WORK
def js(x):return json.dumps(x,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def b64(x):return base64.b64encode(x).decode('ascii')
def compressed(x):return b64(gzip.compress(x.tobytes(),compresslevel=1,mtime=0))
def rows(file):
    with file.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(file,records):
    tmp=file.with_suffix('.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)
    tmp.replace(file)
def gridinfo(r):
    i=int(r['image_id'])
    ref,reject=tiles._load(r)
    gt=np.minimum(ref,8)
    h,w=gt.shape
    he=tiles._read(r,'he')
    assert np.array_equal(tiles._reject(he,ref),reject)
    samples=np.stack([he[y:45*h:45,x:45*w:45,::-1] for y,x in [(22,22),(11,11),(11,33),(33,11),(33,33)]],axis=2)
    lo,hi=samples.min(3),samples.max(3)
    white=(lo>=240).all(2)
    black=(hi<=60).all(2)
    mid=np.partition(lo,2,axis=2)[:,:,2].copy()
    pale=(gt>=0)&(gt!=6)&(mid>=210)&(mid.astype('int16')-cv2.medianBlur(mid,5)>=50)
    qc=((gt<0)+2*reject+4*white+8*black+16*pale).astype('uint8')
    stat=dict(image_id=int(r['image_id']),patient=r['patient'],block=r['block'],split=r['split'],total=int(gt.size),
              unmatched=int((gt<0).sum()),legacy=int(reject.sum()),white=int(white.sum()),black=int(black.sum()),pale=int(pale.sum()),
              extra=int(((qc>0)&((qc&15)==0)).sum()),excluded=int((qc!=0).sum()),eligible=int((qc==0).sum()))
    stat["run_excluded"]=stat["unmatched"]+stat["legacy"]
    stat["run_eligible"]=stat["total"]-stat["run_excluded"]
    stat["split"]="LOPO" if r["split"].startswith("Holdout/") else "rawdata"
    return stat


if __name__=="__main__":
    WORK.mkdir(parents=True,exist_ok=True)
    write(WORK/"qc.csv",[gridinfo(r) for r in tiles.samples()])
