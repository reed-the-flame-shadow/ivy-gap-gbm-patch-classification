"""Combine and plot the matched M5.5 endpoints. Run after audit_epoch40 and compare_epoch40."""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_epoch40 import ARM, EPOCH, CONTROLS, OUT, HOLD, rows, read, check, rv

STYLE = {
    'head_only': ('Classifier only', '#77538F', '--'),
    ARM: ('Full fine-tuning', '#BE5017', '-'),
    'two_stage': ('Two-stage', '#006C75', '-'),
}


def plot(target, training):
    records = rows(target / 'comparison.csv')
    fig, axes = plt.subplots(2, 1, figsize=(11, 7.5), height_ratios=[1.35, 1])
    fig.subplots_adjust(left=.10, right=.845, top=.765, bottom=.135, hspace=.40)
    fig.text(.10, .935, 'ResNet-101   /   Internal validation', fontsize=19, weight='bold', color='#143442')
    fig.text(.10, .882, '20,000 training tiles per class   •   12,000 shared validation tiles   •   Seed 42   •   One run per strategy',
             fontsize=10.7, color='#355463')
    for idx, (ax, metric, label) in enumerate(zip(axes, ['valid_accuracy', 'valid_loss'],
                                                ['A    Accuracy', 'B    Mean cross-entropy (log scale)'])):
        ax.set_title(label, loc='left', fontsize=12, weight='bold', color='#143442', pad=10)
        ax.set_xlim(.5, 45.55)
        ax.set_xticks([1] + list(range(5, 46, 5)))
        ax.spines[['top', 'left', 'right']].set_visible(False)
        ax.spines['bottom'].set_color('#BDCCD0')
        ax.grid(axis='y', color='#DCE4E6', lw=.7)
        ax.tick_params(length=0, pad=6, colors='#355463')
        ax.axvspan(.5, 5.5, color='#ECF3F4', lw=0)
        if idx == 0:
            ax.set_ylim(.24, .68)
            ax.set_yticks([.3, .4, .5, .6])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        else:
            ax.set_yscale('log')
            ax.set_ylim(.5, 5e7)
            ax.set_yticks([1, 100, 1e4, 1e6], ['1', '100', '10,000', '1,000,000'])
            ax.minorticks_off()
            ax.set_xlabel('Epoch', labelpad=6)
        for j, (a, (name, color, ls)) in enumerate(STYLE.items()):
            track = [r for r in records if r['strategy'] == a]
            x = np.array([int(r['epoch']) for r in track])
            y = np.array([float(r[metric]) for r in track])
            check(np.array_equal(x, np.arange(1, int(training[a]['checkpoint_epoch']) + 1))
                  and y[-1] == float(training[a][metric]), 'Endpoint mismatch')
            ax.plot(x, y, color=color, ls=ls, lw=1.9 if idx == 0 else 1.55, label=name)
            ax.scatter(x[-1], y[-1], s=34, color=color, edgecolor='white', linewidth=.8, zorder=5)
            offset = (0, -10, 5) if idx == 0 else (6, 0, -6)
            value = f'{y[-1]:.2%}' if idx == 0 else f'{y[-1]:,.2f}'
            xpad = 7 + (45.55 - x[-1]) * ax.get_position().width * 11 * 72 / 45.05
            arrow = dict(arrowstyle='->', color=color, lw=.9, shrinkB=5) if a == ARM else None
            ax.annotate(f'{value}   E{x[-1]}', (x[-1], y[-1]), xytext=(xpad, offset[j]),
                        textcoords='offset points', va='center', color=color, weight='bold',
                        fontsize=10, arrowprops=arrow)
    axes[0].legend(loc='center left', bbox_to_anchor=(.10, .839), bbox_transform=fig.transFigure,
                   ncol=3, borderaxespad=0, frameon=False, handlelength=2.6)
    fig.text(.10, .025, 'Shading marks the classifier-only phase of the two-stage run. Both fine-tuning strategies include 40 unfrozen epochs.',
             color='#355463', fontsize=9.5)
    fig.savefig(target / 'validation_curves.png', dpi=150, facecolor='white')
    plt.close(fig)


def main():
    target = OUT / 'training'
    training = {r['strategy']: r for r in rows(target / 'summary.csv')}
    check(set(training) == set(STYLE) and int(training[ARM]['checkpoint_epoch']) == EPOCH, 'Training groups')
    plot(target, training)
    check(read(HOLD / 'status.json')['verified'], 'Holdout not verified')
    metadata = read(HOLD / 'protocol.json')['models']
    held = rows(HOLD / 'comparison.csv')
    combined = []
    for a in (*CONTROLS, ARM):
        row = training[a]
        check(metadata[a]['weights'] == row['weights_sha256'], 'Wrong weights')
        raw, = [r for r in held if r['strategy'] == a and r['stage'] == 'raw_12']
        pooled, = [r for r in held if r['strategy'] == a and r['stage'] == 'pooled_12']
        check(raw['checkpoint_epoch'] == pooled['checkpoint_epoch'] == row['checkpoint_epoch'], 'Wrong epoch')
        check(raw['tiles'] == pooled['tiles'] == '2289503', 'Holdout tiles')
        combined.append(dict(strategy=a, checkpoint_epoch=row['checkpoint_epoch'], frozen_epochs=row['frozen_epochs'],
                             full_epochs=row['full_epochs'], valid_accuracy=row['valid_accuracy'],
                             valid_loss=row['valid_loss'], holdout_raw_accuracy12=raw['accuracy12'],
                             holdout_pooled_accuracy12=pooled['accuracy12'],
                             pooled_mean_patient_accuracy12=pooled['mean_patient_accuracy12'],
                             pooled_macro_f1=pooled['macro_f1'], pooled_ct_recall=pooled['ct_recall'],
                             pooled_ct_precision=pooled['ct_precision'], pooled_ct_exact=pooled['ct_exact']))
    with (OUT / 'comparison.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(combined[0]))
        writer.writeheader()
        writer.writerows(combined)
    check(len(rows(HOLD / 'slides.csv')) == 108, 'Expected three strategies on both stages for 18 sections')


if __name__ == '__main__':
    main()
