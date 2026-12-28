"""Check Data S12 validation predictions and losses. Python 3.10+, standard library only."""
import csv
import math
import statistics
from collections import Counter
from pathlib import Path

DIR = Path(__file__).resolve().parent
LABELS = ('PNZ','HBV','IT','LE','MVP','NE','BG','PAN_PNN',
          'CT_Classical','CT_Mesenchymal','CT_Neural','CT_Proneural')
ARMS = {'head_only': 45, 'full_from_start': 40, 'two_stage': 45}


def read(name):
    with (DIR / name).open(encoding='utf-8-sig', newline='') as f:
        yield from csv.DictReader(f)


def require(test, message):
    if not test:
        raise ValueError(message)


def main():
    audit = {r['strategy']: r for r in read('10_validation_loss_audit.csv')}
    endpoints = {r['strategy']: r for r in read('09_validation_checkpoints.csv')}
    seen = {k: {} for k in ARMS}
    scores = {k: [] for k in ARMS}
    for r in read('11_validation_tile_logits.csv'):
        arm, uid = r['strategy'], r['tile_id']
        key = arm + ' / ' + uid
        require(arm in ARMS and int(r['checkpoint_epoch']) == ARMS[arm], key)
        require(uid == r['image_id'] + '_' + r['tile_number'] and uid not in seen[arm], key)
        seen[arm][uid] = tuple(r[k] for k in ('patient','sub_block','section','x_px','y_px','reference'))
        z = [float(r['logit_' + c]) for c in LABELS]
        require(all(map(math.isfinite, z)), key)
        y = LABELS.index(r['reference'])
        top = max(z)
        p = z.index(top)
        require(r['predicted'] == LABELS[p] and int(r['correct']) == (p == y), key)
        # Stable log-sum-exp in double precision. Avoid softmax underflow.
        ce = (top - z[y]) + math.log(math.fsum(math.exp(v - top) for v in z))
        stored = float(r['cross_entropy'])
        require(stored >= 0 and math.isclose(stored, ce, rel_tol=2e-6, abs_tol=2e-6),
                f'{key} cross-entropy mismatch: {stored} vs {ce}')
        scores[arm].append((stored, ce, int(y == p), uid, r['reference'], r['predicted']))

    for a, epoch in ARMS.items():
        vals, ref, end = scores[a], audit[a], endpoints[a]
        require(len(vals) == len(seen[a]) == int(ref['tiles']) == int(end['valid_tiles']) == 12000, a)
        require(seen[a] == seen['head_only'], a + ' unmatched tiles')
        require(Counter(x[4] for x in vals) == {label: 1000 for label in LABELS}, a)
        require(epoch == int(ref['epoch']) == int(end['checkpoint_epoch']), a)
        correct = sum(x[2] for x in vals)
        require(correct == int(ref['correct']) == int(end['valid_correct']), a)
        require(correct/len(vals) == float(ref['accuracy']) == float(end['valid_accuracy']), a)
        losses = sorted(x[0] for x in vals)
        worst = max(vals, key=lambda x: x[0])
        require(worst[3:] == (ref['worst_tile_id'],ref['reference'],ref['predicted']), a)
        require(seen[a][worst[3]][1] == ref['worst_source'], a)
        total = math.fsum(losses)
        metrics = dict(mean_loss=total/len(vals), median_loss=statistics.median(losses),
                       p99_loss=statistics.quantiles(losses, n=100, method='inclusive')[-1],
                       max_loss=worst[0], worst_share=worst[0]/total,
                       loss_above_10=sum(v>10 for v in losses), loss_above_100=sum(v>100 for v in losses))
        for k, value in metrics.items():
            require(math.isclose(value, float(ref[k]), rel_tol=1e-6, abs_tol=1e-9), a+' '+k)
        recalculated = math.fsum(x[1] for x in vals)
        print(f"{a} epoch {epoch}, correct {correct}/{len(vals)}, loss sum {total:,.6f}, "
              f"mean {metrics['mean_loss']:,.8f}, median {metrics['median_loss']:.8f}, "
              f"largest loss {worst[0]:,.8f} at {worst[3]} ({metrics['worst_share']:.6%})")
        print(f"  Recomputed from logits in double precision: mean {recalculated/len(vals):,.8f}, "
              f"largest share {max(x[1] for x in vals)/recalculated:.6%}")
    print('Verified 36,000 predictions for the same 12,000 validation tiles across three strategies.')


if __name__ == '__main__':
    main()
