"""M5.5. Matched ResNet-101 controls, using raw H&E without stain normalization."""
import csv
import gc
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cv2
import numpy as np
import torch
from core import train, train_inputs, tiles, sampling

sys.path.insert(0,str(HERE.parents[1]))
from script import paths, archive
FROZEN = HERE/'frozen'
OUT = paths.WORK/'S12'/'training_runs'
INDEX = FROZEN/'indices.npz'
ARMS = ('head_only', 'full_from_start')
train.OUT = OUT
tiles.ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def check(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def selection():
    for path,digest in read(FROZEN/'checksums.json').items():
        check(sampling.sha(HERE/path)==digest, 'Input changed: '+path)
    cfg=read(FROZEN/'config.json')
    check(cfg==train.parameters(101,20000,INDEX), 'Baseline configuration mismatch')
    check(cfg['indices_sha256']==read(FROZEN/'complete.json')['indices_sha256'], 'Split mismatch')
    check(train.WEIGHTS==HERE/'data/weights' and tiles.TILES_DIR==HERE/'data/tiles','Data paths')
    dev=read(FROZEN/'development.json')
    held=read(FROZEN/'plan.json')['holdout']
    patients={r['patient'] for r in dev}
    check(len(dev)==75 and len(patients)==16 and not patients.intersection(held),'Patient mismatch')
    with np.load(INDEX,allow_pickle=False) as z:
        check(z['image_ids'].tolist()==[int(r['image_id']) for r in dev],'Image ID mismatch')
        s,ids=z['slides'],z['numbers']
    sampling.validate(dev,s,ids,20000)
    return dev,s,ids


def validate(arm):
    folder=OUT/arm
    cfg,done=read(folder/'config.json'),read(folder/'complete.json')
    expected=read(FROZEN/'config.json')
    check(all(cfg[k]==v for k,v in expected.items() if k not in {'phases','selection','frozen','full'}),'Baseline mismatch')
    head=arm=='head_only'
    check(cfg['strategy']==arm and cfg['frozen']==(45 if head else 0) and cfg['full']==(0 if head else 45)
          and not cfg['stain_normalization'],'Incorrect arm')
    hist=rows(folder/'history.csv')
    base=rows(FROZEN/'history.csv')
    check(len(hist)==len(base)==45 and all(int(a['epoch'])==i+1 and a['lr']==b['lr']
          and a['phase']==('frozen' if head else 'full') for i,(a,b) in enumerate(zip(hist,base))),'Unequal training schedule')
    best=max(hist,key=lambda r:float(r['valid_accuracy']))
    checkpoint=torch.load(folder/'best.pt',map_location='cpu',mmap=True,weights_only=True)
    check(checkpoint['epoch']==int(best['epoch'])==done['best_epoch'] and
          checkpoint['best_acc']==float(best['valid_accuracy'])==done['best_valid_accuracy']==done['reloaded_valid_accuracy']
          and checkpoint['config']==cfg and checkpoint['run']==arm,'Checkpoint validation mismatch')
    weights=checkpoint['state_dict']
    init=torch.load(train.WEIGHTS/cfg['weights'],map_location='cpu',mmap=True,weights_only=True)
    buffers=('.running_mean','.running_var','.num_batches_tracked')
    body=[k for k in weights if not k.startswith('fc.') and not k.endswith(buffers)]
    changed=[k for k in body if not torch.equal(weights[k],init[k])]
    check((len(changed)==0 if head else len(changed)>0),'Backbone audit')
    active=read(folder/'trainable.json')
    check(set(active['parameters'])==({'fc.weight','fc.bias'} if head else set(body)|{'fc.weight','fc.bias'}),'Parameter names')
    check(len(checkpoint['optimizer']['state'])==len(active['parameters']), 'Adam state audit')
    same_first_five=[float(a['valid_accuracy'])==float(b['valid_accuracy']) for a,b in zip(hist[:5],base[:5])]
    # Legacy ImageNet files omit num_batches_tracked. PyTorch initializes these buffers to zero.
    steps=cfg['n_train']//cfg['batch_size']
    counters=[int(weights[k])-int(init.get(k,0)) for k in weights if k.endswith('.num_batches_tracked')]
    check(len(counters)>0 and set(counters)=={steps*done['best_epoch']},'Unexpected BN tracking state')
    train.save(folder/'verification.json',dict(backbone_parameter_tensors=len(body),
        changed_backbone_parameter_tensors=len(changed),trainable_count=active['count'],
        bn_batches=counters[0],bn_layers=len(counters),
        matches_baseline_first_5_validation=same_first_five,checkpoint_sha256=sampling.sha(folder/'best.pt'),
        reloaded_valid_accuracy=done['reloaded_valid_accuracy'],schedule_matches=True))
    return done


def compare():
    histories={'two_stage': rows(FROZEN/'history.csv')}
    histories.update({arm:rows(OUT/arm/'history.csv') for arm in ARMS})
    paired=[]
    for i in range(45):
        row=dict(epoch=i+1,lr=histories['two_stage'][i]['lr'])
        for arm,h in histories.items():
            for k in ('train_accuracy','valid_accuracy','train_loss','valid_loss'):
                row[arm+'_'+k]=h[i][k]
        paired.append(row)
    train.save(OUT/'comparison.csv',paired)
    results=[]
    for arm,h in histories.items():
        info=read((FROZEN if arm=='two_stage' else OUT/arm)/'complete.json')
        check(info['indices_sha256']==sampling.sha(INDEX),'Unmatched indices')
        check(info['best_valid_accuracy']==max(float(r['valid_accuracy']) for r in h),'Selection differs')
        results.append(dict(strategy=arm,best_epoch=info['best_epoch'],best_valid_accuracy=info['best_valid_accuracy'],
                            last_valid_accuracy=h[-1]['valid_accuracy'],last_train_accuracy=h[-1]['train_accuracy'],
                            last_valid_loss=h[-1]['valid_loss'],seed=42,seconds=info['seconds']))
    train.save(OUT/'summary.csv',results)
    return results


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    check(torch.cuda.is_available(),'CUDA required')
    selected=selection()
    train.status('verified',queue=ARMS,gpu=torch.cuda.get_device_name(0),indices=sampling.sha(INDEX),
                 n_train=240000,n_valid=12000,stain_normalization=False)
    bank=None
    for arm in ARMS:
        if not (OUT/arm/'complete.json').exists():
            if bank is None:
                bank=train_inputs.load_inputs(lambda msg:train.status('inputs',message=msg),selection=selected)
            train.LAST=OUT/arm/'resume.pt'
            train.train_one(101,20000,bank,torch.device('cuda:0'),index_file=INDEX,strategy=arm)
            gc.collect()
            torch.cuda.empty_cache()
        report=validate(arm)
        train.status('checked',**report)
    train.status('complete',summary=compare())


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'worker.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            main()
        except BaseException as e:
            train.status('stopped',error=repr(e))
            raise
