"""Export S12 validation logits by replaying the three existing checkpoints."""
import csv
import io
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import train_inputs, cv2, torch, np, selection, rows, check, tiles, sampling, INDEX, paths, archive
from torchvision.models import resnet101
from torch.nn.functional import cross_entropy

S3 = paths.SUPPLEMENT / 'Data_S3_Tile_IDs'
S12 = archive.S12
OUTPUT = paths.WORK / 'S12' / '11_validation_tile_logits.csv'
MODELS = archive.control_paths()
META = ('patient', 'sub_block', 'section', 'image_id', 'tile_number', 'tile_id', 'x_px', 'y_px')
CODES = list(tiles.NAMES)


def metadata(dev, s, n):
    check(sampling.sha(INDEX) == sampling.sha(S3 / 'indices.npz'), 'S3 sampling mismatch')
    refs = {}
    with (S3 / 'tile_ids.csv').open(encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            if r['internal_validation'] != '1':
                continue
            check(all(r[k]=='0' for k in ('train_5000','train_10000','train_20000')), 'Overlap with training')
            check(r['tile_id'] not in refs, 'Duplicate S3 identifier')
            refs[r['tile_id']] = r
    check(len(refs)==12000 and s.shape==n.shape==(12,1000), 'Wrong validation size')
    ordered = []
    for i, (slide, number) in enumerate(zip(s.ravel(), n.ravel(), strict=True)):
        d = dev[int(slide)]
        r = refs.pop(f"{d['image_id']}_{int(number)}")
        x, y = divmod(int(number)-1, int(d['height'])//45)
        check(r['class']==CODES[i//1000] and int(r['index_column_1based'])==20001+i%1000, 'Class or rank mismatch')
        check(r['patient']==d['patient'] and r['sub_block']==d['block'] and int(r['section'])==int(d['section'])
              and r['image_id']==d['image_id'] and int(r['tile_number'])==int(number)
              and (int(r['x_px']),int(r['y_px']))==(x*45,y*45), 'S3 metadata mismatch')
        ordered.append([r[k] for k in META])
    check(not refs, 'Missing S3 tiles')
    return ordered


@torch.inference_mode()
def evaluate(arm, bank, checkpoint, audit, writer, meta):
    epoch, path = MODELS[arm]
    check(sampling.sha(path)==checkpoint['weights_sha256'], 'Weight mismatch for '+arm)
    ck = torch.load(path, map_location='cpu', weights_only=True)
    check(ck['epoch']==epoch==int(checkpoint['checkpoint_epoch'])==int(audit['epoch']), 'Endpoint mismatch')
    check(ck['config']['indices_sha256']==sampling.sha(INDEX) and ck['config']['batch_size']==64, 'Input protocol')
    check(ck['run']==('resnet101_20000' if arm=='two_stage' else arm), 'Wrong model')
    model = resnet101(weights=None, num_classes=12)
    model.load_state_dict(ck['state_dict'], strict=True)
    model.eval().cuda()
    logits = torch.cat([model(x.cuda()).cpu() for x in bank.split(64)])
    truth = torch.arange(12).repeat_interleave(1000)
    loss = cross_entropy(logits, truth, reduction='none').double().numpy()
    pred = logits.argmax(1)
    check(logits.dtype==torch.float32 and logits.shape==(12000,12) and torch.isfinite(logits).all()
          and np.isfinite(loss).all(), 'Invalid outputs')
    correct = int((pred==truth).sum())
    check(correct==int(checkpoint['valid_correct'])==int(audit['correct']), 'Accuracy mismatch')
    worst = int(loss.argmax())
    check(meta[worst][META.index('tile_id')]==audit['worst_tile_id'] and
          CODES[int(pred[worst])]==audit['predicted'] and CODES[int(truth[worst])]==audit['reference'], 'Worst tile mismatch')
    stats = dict(mean_loss=loss.mean(), median_loss=np.median(loss), p99_loss=np.percentile(loss,99),
                 max_loss=loss.max(), worst_share=loss.max()/loss.sum(),
                 loss_above_10=(loss>10).sum(), loss_above_100=(loss>100).sum())
    for k, v in stats.items():
        check(np.isclose(v,float(audit[k]),rtol=1e-6,atol=1e-9), f'{arm} {k} differs: {v} vs {audit[k]}')
    for row, y, p, z, l in zip(meta, truth.tolist(), pred.tolist(), logits.tolist(), loss.tolist(), strict=True):
        writer.writerow([arm, epoch, *row, CODES[y], CODES[p], int(p==y), *z, l])
    print(arm, epoch, correct, loss.sum(), stats, flush=True)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    check(torch.cuda.is_available(), 'CUDA needed to replay the validation audit')
    checkpoints = {r['strategy']: r for r in rows(S12 / '09_validation_checkpoints.csv')}
    audits = {r['strategy']: r for r in rows(S12 / '10_validation_loss_audit.csv')}
    dev, s, n = selection()
    s, n = s[:,20000:], n[:,20000:]
    meta = metadata(dev,s,n)
    print('Verified the 12000 S3 tile IDs, labels, coordinates and validation membership.', flush=True)
    bank = train_inputs.load_inputs(selection=(dev,s,n)).reshape(12000,3,32,32)
    buffer = io.StringIO(newline='')
    writer = csv.writer(buffer,lineterminator='\n')
    writer.writerow(['strategy','checkpoint_epoch',*META,'reference','predicted','correct',
                     *['logit_'+code for code in CODES],'cross_entropy'])
    for arm in MODELS:
        evaluate(arm,bank,checkpoints[arm],audits[arm],writer,meta)
    data = buffer.getvalue().encode('utf-8-sig')
    check(not OUTPUT.exists() or OUTPUT.read_bytes()==data, 'A different export exists. Review before replacing.')
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    if not OUTPUT.exists():
        with OUTPUT.open('xb') as f:
            f.write(data)
    print(OUTPUT, len(data), flush=True)


if __name__=='__main__':
    main()
