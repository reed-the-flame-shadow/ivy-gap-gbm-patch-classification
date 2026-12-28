"""Score the final cohort. Archived predictions are read-only, new inference is isolated."""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import shared_memory

import numpy as np

if __package__:
    from . import sampling, tiles, evaluate_holdout as ev, holdout_report as report
    from . import paths, archive
else:
    import sampling, tiles, evaluate_holdout as ev, holdout_report as report
    import paths, archive

BASE = paths.WORK
OUT = BASE / "main"
TRAIN = paths.MODELS
KEYS = ['raw_12','pooled_12']
RUNS = [f'resnet{arch}_{size}' for arch in (101,18) for size in sampling.SIZES]


def save(path, s):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(s,encoding='utf8')
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt==5:
                raise
            time.sleep(.3)


def log(state, **kw):
    data = dict(pid=os.getpid(),time=datetime.now().astimezone().isoformat(timespec='seconds'),state=state,**kw)
    s = json.dumps(data,ensure_ascii=False)
    save(OUT/'status.json',s)
    print(s, flush=True)


def write(name, records):
    if not records:
        return
    import io
    stream = io.StringIO(newline='')
    w = csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(records)
    save(OUT/name,'\ufeff'+stream.getvalue())


def configuration(run, index_file=sampling.FILE):
    cfg = json.loads((TRAIN/run/'config.json').read_text('utf8'))
    f = TRAIN/run/'best.pt'
    info = json.loads((TRAIN/run/'complete.json').read_text('utf8'))
    if (info['run'] != run or info['indices_sha256']!=sampling.sha(index_file)
        or cfg['indices_sha256']!=info['indices_sha256'] or cfg['batch_size']!=ev.BATCH
        or cfg['size']!=32 or cfg['n_train']!=cfg['per_class']*12
        or f"resnet{cfg['arch']}_{cfg['per_class']}"!=run):
        raise ValueError('权重或抽样不符 '+run)
    return dict(run=run, weights=sampling.sha(f), best_epoch=info['best_epoch'],
                best_valid_accuracy=info['best_valid_accuracy'], config=cfg)


def predictor(meta):
    import torch
    from torchvision.models import resnet18, resnet101
    run = meta['run']
    cfg = meta['config']
    ck = torch.load(TRAIN/run/'best.pt',map_location='cpu',weights_only=True)
    if (ck['run']!=run or ck['epoch']!=meta['best_epoch'] or ck['config']!=cfg
        or ck['best_acc']!=meta['best_valid_accuracy']):
        raise ValueError('最佳验证轮次不符 '+run)
    net = {101:resnet101,18:resnet18}[cfg['arch']](weights=None,num_classes=12)
    net.load_state_dict(ck['state_dict'], strict=True)
    return ev.predict_blocks(net.eval().cuda(),cfg)


def file_for(run, row):
    return OUT/run/'predictions'/(row['image_id']+'.npz')


def cached(path, key, ref):
    if path.is_file():
        with np.load(path,allow_pickle=False) as z:
            if str(z['source'])==key and np.array_equal(z['labels'],ref):
                preds = [z[k] for k in KEYS]
                if all(a.max()<12 and np.array_equal(a>=0,ref>=0) for a in preds):
                    return preds
    return None


def persist(path, key, ref, raw, pooled):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp=path.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,source=key,labels=ref,raw_12=raw,pooled_12=pooled,
                        truth=np.where(ref>=0,np.minimum(ref,8),-1).astype('int8'))
    tmp.replace(path)


def archived(run,row,weights,ref):
    path = archive.prediction(run,row)
    pred = cached(path, weights+":"+archive.stamp(row),ref)
    if pred is None:
        raise ValueError("Missing or stale archive: "+str(path))
    return pred


class Scores:
    def __init__(self, rows, roles=None):
        self.stats = {}
        self.rows = rows
        self.num = defaultdict(int)
        self.separate = roles is not None
        self.target = dict(roles) if roles is not None else {r['image_id']:r['split'] for r in rows}
        for r in rows:
            self.num[self.target[r['image_id']]]+=1

    def add(self, run, row, ref, preds):
        split = self.target[row['image_id']]
        for stage, pred in zip(KEYS,preds,strict=True):
            if pred.shape != ref.shape or not np.array_equal(pred>=0,ref>=0) or pred.max()>=12:
                raise ValueError('预测范围或标签不符 '+row['block'])
            self.stats[run,split,row['patient'],row['block'],row['image_id'],stage] = report.matrix(ref,pred)

    def score(self, m):
        values = report.score(m)
        if self.separate:
            for key in ('ct_to_vessel', 'vessel_to_ct', 'vessel_recall', 'vessel_precision'):
                values.pop(key)
            for i in (1,4):
                name = tiles.NAMES[i].lower()
                values[name+'_recall'] = report.div(m[i,i], m[i].sum())
                values[name+'_precision'] = report.div(m[i,i], m[:,i].sum())
                values['ct_to_'+name] = report.div(m[8:,i].sum(), m[8:].sum())
                values[name+'_to_ct'] = report.div(m[i,8:].sum(), m[i].sum())
        return values

    def publish(self):
        slides, summary, patients, classes, matrix = [], [], [], [], []
        by_split = defaultdict(lambda: np.zeros((12,12),np.int64))
        by_patient = defaultdict(lambda: np.zeros((12,12),np.int64))
        counts = defaultdict(int)
        for (run,split,p,b,ident,stage),m in self.stats.items():
            by_split[run,split,stage] += m
            by_patient[run,split,p,stage] += m
            counts[run,split,stage]+=1
            slides.append(dict(run=run,split=split,patient=p,block=b,image_id=ident,stage=stage,**self.score(m)))
        for (run,split,p,stage),m in by_patient.items():
            patients.append(dict(run=run,split=split,patient=p,stage=stage,**self.score(m)))
        for (run,split,stage),m in by_split.items():
            common = dict(run=run,split=split,stage=stage,slides=counts[run,split,stage],expected=self.num[split])
            summary.append(dict(**common, **self.score(m)))
            classes.extend(dict(**common,**a) for a in report.class_rows(m))
            for k,name in enumerate(tiles.NAMES):
                matrix.append(dict(**common,reference=name,**dict(zip(tiles.NAMES,m[k].tolist()))))
        for name, values in [('summary',summary),('patients',patients),('slides',slides),
                             ('classes',classes),('confusion',matrix)]:
            write(name+'.csv', values)


def evaluate(runs, cache_only=False, *, rows=None, roles=None, index_file=sampling.FILE, on_slide=None,
             on_publish=None, model_info=None, load_predictor=None):
    if rows is None:
        if __package__:
            from . import eval_remaining
        else:
            import eval_remaining
        rows,roles=eval_remaining.cohort()
    meta=model_info or {r:configuration(r, index_file) for r in runs}
    result=Scores(rows, roles)
    pending=[]
    for row in rows:
        ref=tiles.read_labels(row)
        key=sampling.sha(tiles.index_path(row))
        need=[]
        for run,record in meta.items():
            stamp=record['weights']+':'+key
            path=file_for(run,row)
            preds=cached(path,stamp,ref)
            if preds is None:
                need.append(run)
            else:
                result.add(run,row,ref,preds)
                if on_slide:
                    on_slide(row,ref,*preds)
        if need:
            pending.append((row,ref,key,need))
    result.publish()
    if on_publish:
        on_publish(result)
    if cache_only:
        print('verified cached slides',len(result.stats)//2)
        return
    save(OUT/'protocol.json',json.dumps(dict(models=meta,splits=result.num,rows=[r['image_id'] for r in rows],
        qc='legacy exact five points, valid grid positions only',pool='[3,5] x 3, 12 classes',
        report='Same-source exploratory holdout. Development includes sampled tiles. HBV and MVP separate.',
        role_by_image=result.target),indent=2))
    if not pending:
        return
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Fresh inference requires CUDA. Use the default cached evaluation for CPU.")
    torch.set_num_threads(1)
    start=time.monotonic()
    cap=max(int((ref>=0).sum()) for _,ref,_,_ in pending)*32*32*3
    mems=[]
    try:
        for i in range(min(3,len(pending))):
            mems.append(shared_memory.SharedMemory(create=True,size=cap))
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with ProcessPoolExecutor(max_workers=len(mems)) as pool, torch.inference_mode(), torch.cuda.stream(stream):
            future=[pool.submit(ev.prepare,pending[i][0],mem.name) for i,mem in enumerate(mems)]
            predict={run:(load_predictor or predictor)(m) for run,m in meta.items()}
            for i,(row,ref,key,need) in enumerate(pending):
                j=i%len(mems)
                n=future[j].result()
                assert n==(ref>=0).sum()
                imgs=np.ndarray((n,32,32,3),np.uint8,buffer=mems[j].buf)
                for run in need:
                    log('evaluating',run=run,block=row['block'],done=len(result.stats)//2,total=len(runs)*len(rows),
                        elapsed=round(time.monotonic()-start))
                    raw=np.full(ref.T.shape,-1,np.int8)
                    raw[ref.T>=0]=predict[run](imgs)
                    raw=raw.T.copy()
                    pooled=ev.smooth(raw)
                    result.add(run,row,ref,[raw,pooled])
                    persist(file_for(run,row),meta[run]['weights']+':'+key,ref,raw,pooled)
                    if on_slide:
                        on_slide(row,ref,raw,pooled)
                del imgs
                if i+len(mems)<len(pending):
                    future[j]=pool.submit(ev.prepare,pending[i+len(mems)][0],mems[j].name)
                result.publish()
                if on_publish:
                    on_publish(result)
    finally:
        for mem in mems:
            mem.close()
            mem.unlink()
    assert len(result.stats)==len(rows)*len(runs)*2


if __name__=="__main__":
    if __package__:
        from .eval_remaining import main
    else:
        from eval_remaining import main
    main()
