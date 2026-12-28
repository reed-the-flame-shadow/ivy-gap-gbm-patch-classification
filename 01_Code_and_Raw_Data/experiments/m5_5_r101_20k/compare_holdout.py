"""Entry point for the archived S12 endpoints. The full-from-start endpoint is epoch 40."""
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]))
from script import review_evaluate as rv, eval_remaining as er, paths, tiles, sampling, archive

FROZEN=HERE/'frozen'
INDEX=FROZEN/'indices.npz'
TRAIN=paths.MODELS/'S12'
RUN='resnet101_20000'
ALL=('two_stage','head_only','full_from_start')
read=er.read
rows=er.qc.rows
sha=sampling.sha


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def configurations():
    models={}
    for name, (epoch, f) in archive.control_paths().items():
        cfg=read(f.parent/'config.json')
        run=RUN if name=='two_stage' else name
        check(cfg['indices_sha256']==sha(INDEX)==sha(er.v.INDEX),'Index mismatch')
        check(cfg['arch']==101 and cfg['per_class']==20000 and cfg.get('strategy','two_stage')==name,'Strategy mismatch')
        log=rows(f.parent/'history.csv')
        check(int(log[epoch-1]['epoch'])==epoch,'Missing checkpoint history')
        models[name]=dict(run=run, config=cfg, weights=sha(f), checkpoint_epoch=epoch,
                          checkpoint=f.relative_to(paths.MODELS).as_posix(),valid_accuracy=float(log[epoch-1]['valid_accuracy']))
    return models


if __name__=='__main__':
    sys.path.insert(0,str(HERE))
    from compare_epoch40 import main
    main()
