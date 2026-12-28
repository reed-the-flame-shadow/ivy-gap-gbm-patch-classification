"""M5.5 post hoc sensitivity analysis, matching 40 epochs of full fine-tuning."""
from pathlib import Path
from collections import Counter
import sys
import json
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_holdout as original
from compare_holdout import rv, er, tiles, read, rows, sha, check, TRAIN, INDEX, FROZEN

OUT = original.paths.WORK / 'S12'
HOLD = OUT / 'holdout'
ARM = 'full_from_start'
CKPT = TRAIN / ARM / 'epoch_40.pt'
EPOCH = 40
CONTROLS = ('two_stage', 'head_only')


def checkpoint():
    import torch
    ck = torch.load(CKPT, map_location='cpu', weights_only=True)
    cfg = read(TRAIN / ARM / 'config.json')
    check(ck['run'] == ARM == cfg['strategy'] and ck['config'] == cfg, 'Checkpoint configuration')
    check(cfg['indices_sha256'] == sha(INDEX) and cfg['frozen'] == 0 and cfg['arch'] == 101, 'Training protocol')
    check(ck['epoch'] == len(ck['history']) == EPOCH, 'Expected the end of epoch 40')
    history = rows(TRAIN / ARM / 'history.csv')
    for i, r in enumerate(ck['history']):
        check(r['epoch'] == i + 1 and r['phase'] == 'full' and
              all(str(r[k]) == v for k, v in history[i].items()), 'Training log mismatch')
    return ck


def evaluate(infer=False):
    import torch
    from torchvision.models import resnet101
    manifest, roles = er.cohort()
    held = [r for r in manifest if roles[r['image_id']] == 'LOPO']
    targets = {r['image_id']: 'LOPO' for r in held}
    check(Counter(r['patient'] for r in held)=={'W13':5,'W21':5,'W27':4,'W48':4},'Holdout changed')
    check(read(FROZEN / 'plan.json')['submission_manifest_sha256'] == sha(er.paths.SAMPLES_FILE),
          'Final cohort manifest changed')
    dev=read(FROZEN/'development.json')
    for name in ('patient','image_id','he_sha256'):
        check(not {r[name] for r in dev} & {r[name] for r in held},'Cohort overlap')
    models=original.configurations()
    check(set(models)==set(original.ALL),'Missing model')
    check(checkpoint()['config']==models[ARM]['config'],'Wrong epoch')
    rv.save(HOLD/'protocol.json',json.dumps(dict(models=models,images=targets,
        source="inference" if infer else "archive",review_manifest=sha(er.SOURCE/'samples.csv')),indent=2))

    def predictor(meta):
        f=original.paths.MODELS / meta['checkpoint']
        ck=torch.load(f,map_location="cpu",weights_only=True)
        check(ck['epoch']==meta['checkpoint_epoch'] and ck['config']==meta['config'] and ck['run']==meta['run'],'Wrong weights')
        net=resnet101(weights=None,num_classes=12)
        net.load_state_dict(ck['state_dict'],strict=True)
        return rv.ev.predict_blocks(net.eval().cuda(),ck['config'])

    rv.OUT=HOLD/'evaluation'
    if infer:
        rv.evaluate(original.ALL,rows=held,roles=targets,index_file=INDEX,model_info=models,load_predictor=predictor)
    scores=rv.Scores(held,targets)
    for r in held:
        labels=tiles.read_labels(r)
        for a in original.ALL:
            meta=models[a]
            if infer:
                stamp=meta['weights']+':'+sha(tiles.index_path(r))
                preds=rv.cached(rv.file_for(a,r),stamp,labels)
                check(preds is not None,'Incomplete predictions')
            else:
                preds=rv.archived(meta['run'],r,meta['weights'],labels)
            scores.add(a,r,labels,preds)
    check(len(scores.stats) == 108, 'Missing maps')
    rv.OUT = HOLD
    scores.publish()
    patients, classes = rows(HOLD / 'patients.csv'), rows(HOLD / 'classes.csv')
    results = []
    for r in rows(HOLD / 'summary.csv'):
        arm, stage = r['run'], r['stage']
        check(int(r['tiles']) == 2289503, 'Tile mismatch')
        def values(data, field):
            return [float(x[field]) for x in data if x['run'] == arm and x['stage'] == stage]
        indiv, f1 = values(patients, 'accuracy12'), values(classes, 'f1')
        check(len(indiv) == 4 and len(f1) == 12, 'Missing subgroup')
        results.append(dict(strategy=arm, checkpoint_epoch=EPOCH if arm == ARM else 45, stage=stage,
                            patients=4, sections=18, tiles=int(r['tiles']), accuracy12=float(r['accuracy12']),
                            mean_patient_accuracy12=float(np.mean(indiv)), macro_f1=float(np.mean(f1)),
                            ct_recall=float(r['ct_recall']), ct_precision=float(r['ct_precision']),
                            ct_exact=float(r['ct_exact'])))
    expected={(r['strategy'],r['stage']):r for r in rows(original.archive.S12/'04_holdout_metrics.csv')}
    check(len(results)==len(expected)==6,'Missing comparison rows')
    for result in results:
        target=expected[result['strategy'],result['stage']]
        for key in ('checkpoint_epoch','sections','tiles','patients','accuracy12','macro_f1','ct_recall','ct_precision','ct_exact'):
            check(np.isclose(float(target[key]),result[key]),'Data S12 mismatch: '+key)
    rv.write('comparison.csv', results)
    rv.log('complete', verified=True, summary=results)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--infer',action='store_true',help='Run new CUDA inference on the 18 holdout sections')
    args=parser.parse_args()
    HOLD.mkdir(parents=True,exist_ok=True)
    with er.exclusive(HOLD/'worker.lock'):
        rv.OUT=HOLD
        rv.log('starting',verified=False)
        try:
            evaluate(args.infer)
        except BaseException as exc:
            rv.OUT=HOLD
            rv.log('stopped',verified=False,error=repr(exc))
            raise


if __name__=='__main__':
    main()
