"""Publication-sized figures drawn solely from report CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

from .tables import CATEGORIES, read_csv

BLUE, ORANGE = '#0072B2', '#D55E00'


def render(tables: Path, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'font.size': 8, 'axes.labelsize': 9, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none', 'axes.spines.top': False,
                         'axes.spines.right': False}):
        _render(tables, output)


def save(fig, output: Path, name: str) -> None:
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(output / f'{name}.{ext}', dpi=300)


def _render(tables: Path, output: Path) -> None:
    rows = read_csv(tables / 'image_ranking.csv')
    fig, ax = plt.subplots(figsize=(7.09, 3.8), layout='constrained')
    for i, row in enumerate(rows):
        mean = float(row['mean_influence'])
        ax.errorbar(i, mean, yerr=float(row['std_influence']), fmt='o', ms=3,
                    lw=.7, capsize=2, color=BLUE if mean >= 0 else ORANGE)
    ax.axhline(0, color='.4', lw=.6)
    ax.set_xticks(range(len(rows)), [r['label'] for r in rows], rotation=65, ha='right', fontsize=7)
    ax.set_ylabel('Mean TracIn influence (± fold SD)')
    ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    ax.grid(axis='y', alpha=.15)
    save(fig, output, 'image_ranking')
    plt.close(fig)

    labels = {r['filename']: r for r in read_csv(tables / 'image_labels.csv')}
    pairs = read_csv(tables / 'image_pairs.csv')
    limit = max(abs(float(r['mean_influence'])) for r in pairs) or 1.0
    cmap = LinearSegmentedColormap.from_list('influence', [ORANGE, 'white', BLUE])
    strains = sorted({r['strain'] for r in labels.values()})
    media = sorted({r['medium'] for r in labels.values()})
    palette = plt.get_cmap('tab20')
    colors = {key: {v: palette(i) for i, v in enumerate(values)} for key, values in [('strain', strains), ('medium', media)]}
    with PdfPages(output / 'influence_matrices.pdf') as pdf:
        for path in sorted(tables.glob('matrix_fold_*.csv')):
            matrix = read_csv(path)
            train = [r['training_source_id'] for r in matrix]
            val = [k for k in matrix[0] if k != 'training_source_id']
            values = np.array([[float(r[v]) for v in val] for r in matrix])
            fig, ax = plt.subplots(figsize=(7.09, max(5.8, len(train) * .145 + 1.2)))
            fig.subplots_adjust(left=.33, right=.83, bottom=.19, top=.88)
            im = ax.imshow(values, cmap=cmap, vmin=-limit, vmax=limit, aspect='auto', interpolation='nearest')
            ax.set_xticks(range(len(val)), [labels[v]['label'] for v in val], rotation=60, ha='right', fontsize=7)
            ax.set_yticks(range(len(train)), [labels[t]['label'] for t in train], fontsize=7)
            ax.set_xlabel('Validation image')
            ax.set_ylabel('Training image')
            ax.tick_params(axis='y', pad=22)
            for key, offset in [('strain', 0), ('medium', 1)]:
                strip = ax.inset_axes([-.065 + offset * .027, 0, .022, 1])
                strip.imshow(np.array([colors[key][labels[t][key]] for t in train])[:, None, :], aspect='auto')
                strip.set_axis_off()
                strip = ax.inset_axes([0, 1.01 + offset * .025, 1, .02])
                strip.imshow(np.array([colors[key][labels[v][key]] for v in val])[None, :, :], aspect='auto')
                strip.set_axis_off()
            for names, horizontal in [(train, True), (val, False)]:
                for i in range(1, len(names)):
                    before, after = labels[names[i-1]], labels[names[i]]
                    if (before['strain'], before['medium']) != (after['strain'], after['medium']):
                        (ax.axhline if horizontal else ax.axvline)(i-.5, color='.55', lw=.4)
            from matplotlib.patches import Patch
            handles = [Patch(color=colors[key][v], label=f'{key}: {v}') for key in colors for v in colors[key]]
            fig.legend(handles=handles, loc='upper center', ncol=4, fontsize=7, frameon=False)
            cax = fig.add_axes([.87, .3, .02, .42])
            fig.colorbar(im, cax=cax, label='Mean TracIn influence')
            save(fig, output, path.stem)
            pdf.savefig(fig)
            plt.close(fig)

    rows = read_csv(tables / 'condition_by_validation.csv')
    summary = read_csv(tables / 'condition_summary.csv')
    fig, ax = plt.subplots(figsize=(7.09, 3.2), layout='constrained')
    rng = np.random.default_rng(42)
    for i, category in enumerate(CATEGORIES):
        values = [float(r['normalized_mean']) for r in rows if r['category'] == category and r['normalized_mean'] != '']
        ax.scatter(i + rng.uniform(-.15, .15, len(values)), values, s=12, alpha=.4, color=BLUE, linewidths=0)
        row = next(r for r in summary if r['category'] == category)
        if row['normalized_mean']:
            ax.scatter(i, float(row['normalized_mean']), marker='D', s=38, color='black', zorder=3)
    ax.axhline(0, color='.4', lw=.6)
    ax.set_xticks(range(4), [c.replace(' / ', '\n') for c in CATEGORIES])
    ax.set_ylabel('Normalized mean influence')
    ax.scatter([], [], s=12, color=BLUE, alpha=.4, label='Validation image')
    ax.scatter([], [], s=38, marker='D', color='black', label='Equal-fold mean')
    ax.legend(frameon=False)
    ax.grid(axis='y', alpha=.15)
    save(fig, output, 'cross_condition_influence')
    plt.close(fig)
