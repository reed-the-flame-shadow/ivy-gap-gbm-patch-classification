"""Replay the actual epoch-40 checkpoint on the original validation set and report matched endpoints."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_epoch40 import checkpoint, ARM, EPOCH, CONTROLS, OUT, TRAIN, FROZEN, rows, check, read, sha, CKPT
from audit_validation import main as replay_all, train
from compare_holdout import configurations


def audit():
    records = replay_all()
    check([r['strategy'] for r in records] == [*CONTROLS, ARM], 'Unexpected arms')
    summary, series = [], []
    original = configurations()
    for r in records:
        a = r['strategy']
        end = EPOCH if a == ARM else 45
        directory = FROZEN if a == 'two_stage' else TRAIN / a
        log = rows(directory / 'history.csv')[:end]
        frozen = {'two_stage': 5, 'head_only': 45, ARM: 0}[a]
        check([row['phase'] for row in log] == ['frozen'] * frozen + ['full'] * (end - frozen), 'Phases')
        check([int(row['epoch']) for row in log] == list(range(1, end + 1)), 'Epoch numbers')
        last = log[-1]
        acc = float(last['valid_accuracy'])
        check(int(r['epoch']) == end and float(r['accuracy']) == acc == int(r['correct']) / 12000, 'Validation counts')
        check(np.isclose(float(r['mean_loss']), float(last['valid_loss']), rtol=.0001), 'Loss')
        if a in CONTROLS:
            check(original[a]['checkpoint_epoch'] == end and original[a]['valid_accuracy'] == acc, 'Control record')
        summary.append(dict(strategy=a, checkpoint_epoch=end, frozen_epochs=frozen, full_epochs=end - frozen,
                            selection='fixed_endpoint_post_hoc' if a == ARM else 'original_validation_best',
                            seed=original[a]['config']['seed'], train_accuracy=last['train_accuracy'],
                            valid_correct=r['correct'], valid_tiles=12000, valid_accuracy=acc,
                            valid_loss=last['valid_loss'], last_lr=last['lr'],
                            weights_sha256=sha(CKPT) if a == ARM else original[a]['weights']))
        series.extend(dict(strategy=a, **row) for row in log)
    target = OUT / 'training'
    target.mkdir(parents=True, exist_ok=True)
    train.save(target / 'validation_audit.csv', records)
    train.save(target / 'summary.csv', summary)
    train.save(target / 'comparison.csv', series)
    print('Validation records checked', flush=True)


if __name__ == '__main__':
    audit()
