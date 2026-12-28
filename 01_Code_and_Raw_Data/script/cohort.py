"""核验最终切片与抽样索引，可单独训练每类 20,000 个图块的 ResNet-101。"""
import argparse
from collections import Counter
import json
import os

import numpy as np

if __package__:
    from . import extra_qc, sampling, tiles
    from .paths import COHORT_DIR, FINAL_SELECTION, MODELS, WORK
else:
    import extra_qc, sampling, tiles
    from paths import COHORT_DIR, FINAL_SELECTION, MODELS, WORK

BASE = COHORT_DIR
OUT = WORK / 'training'
PLAN = BASE / 'plan.json'
INDEX = BASE / 'indices.npz'
N, TOTAL, RUN = 20000, 45, 'resnet101_20000'
HOLDOUT = sampling.HOLDOUT


def manifest():
    """Check the shared final roster and trace the reviewed and added holdout sections."""
    rows = extra_qc.rows(sampling.experiment_source())
    dev = [r for r in rows if r["split"] == "rawdata"]
    held = [r for r in rows if r["split"] == "LOPO"]
    if (len(rows) != 93 or len(dev) != 75 or len({r["patient"] for r in dev}) != 16
            or any(r["patient"] in HOLDOUT or r["used_in_fit"] != "1" for r in dev)
            or Counter(r["patient"] for r in held) != {"W13": 5, "W21": 5, "W27": 4, "W48": 4}
            or any(r["used_in_fit"] != "0" for r in held)
            or any(len({r[k] for r in rows}) != len(rows) for k in ("image_id", "sample", "he_sha256", "anno_sha256"))
            or len({(r["specimen"], r["section"]) for r in rows}) != len(rows)):
        raise ValueError("Invalid development or holdout roster")

    choices = json.loads((FINAL_SELECTION / "choices.json").read_text(encoding="utf-8-sig"))
    reviewed = {r["image_id"] for r in held if r["review_replacement"] == "1"}
    added = choices["additional_sections"]
    selected = {r["image_id"] for r in held if r["outcome_selected"] == "1"}
    if (sorted(reviewed) != sorted(choices["reviewed_sections"]) or len(added) != 2
            or reviewed.intersection(added) or selected != reviewed.union(added)):
        raise ValueError("Holdout selection history does not match the final roster")
    for r in held:
        if r["image_id"] in added:
            entry = added[r["image_id"]]
            if any(r[k] != str(entry[k]) for k in ("patient", "section", "block", "specimen", "ct_subtypes")):
                raise ValueError("Additional section mismatch " + r["image_id"])
    return rows


def cohort():
    rows = manifest()
    dev = [tiles.physical(r) for r in rows if r["split"] == "rawdata"]
    held = [tiles.physical(r) for r in rows if r["split"] == "LOPO"]
    return dev, held


def prepare():
    sampling.experiment_source()


def selection():
    dev,held=cohort()
    plan=json.loads(PLAN.read_text('utf8'))
    if (plan['submission_manifest_sha256']!=sampling.sha(tiles.SAMPLES_FILE) or plan['indices_sha256']!=sampling.sha(INDEX)
            or plan['classes']!=list(tiles.NAMES) or plan['holdout']!=sorted(HOLDOUT)
            or plan['total_epochs']!=TOTAL or sampling.VALID!=1000 or sampling.SEED!=42):
        raise ValueError("抽样版本异常")
    with np.load(INDEX,allow_pickle=False) as z:
        if z['image_ids'].tolist()!=[int(r['image_id']) for r in dev]:
            raise ValueError("训练片编号不符")
        s,ids = z['slides'],z['numbers']
    sampling.validate(dev,s,ids,N)
    if any(len(np.unique(a))!=len(dev) for a in (s[:,:N],s[:,N:])):
        raise ValueError("有训练切片未抽到图块")
    print('Verified:',s[:,:N].size,'train',s[:,N:].size,'valid',len(dev),'development slides,',
          len(held),'held slides',sorted(HOLDOUT),flush=True)
    return dev,s,ids


def fit(selection_data):
    import torch
    if __package__:
        from . import train, train_inputs
    else:
        import train, train_inputs
    train.OUT, train.LAST = OUT, OUT/'resume.pt'
    try:
        torch.set_num_threads(1)
        if not torch.cuda.is_available():
            raise RuntimeError('需要 CUDA')
        cfg=train.parameters(101,N,INDEX)
        baseline=json.loads((MODELS/RUN/'config.json').read_text('utf8'))
        if (cfg!=baseline or cfg['full']!=40 or cfg['indices_sha256']!=sampling.sha(INDEX)
                or cfg['frozen']!=5 or cfg['batch_size']!=64
                or train.SEED!=42 or sampling.sha(train.WEIGHTS/cfg['weights'])!=cfg['weights_sha256']):
            raise ValueError("归档训练配置或预训练权重校验失败")
        if (OUT/RUN/'complete.json').exists():
            print('Already complete')
            return
        train.save(OUT/'queue.json',[cfg])
        train.status('started',gpu=torch.cuda.get_device_name(0),queue=[RUN],run=RUN)
        bank=train_inputs.load_inputs(lambda msg:train.status('inputs',run=RUN,message=msg),selection=selection_data)
        result=train.train_one(101,N,bank,torch.device('cuda:0'),index_file=INDEX)
        train.save(OUT/'results.csv',[result])
        train.status('complete',runs=1,run=RUN)
    except BaseException as exc:
        train.status('stopped',run=RUN,error=repr(exc))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'queue.lock').open('a+b') as lock:
        lock.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        prepare()
        data=selection()
        if not args.prepare:
            fit(data)
