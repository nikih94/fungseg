"""Validate saved results and construct reproducible reporting tables."""
from __future__ import annotations

import csv
import math
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

CATEGORIES = ('Same strain / same medium', 'Same strain / different medium',
              'Different strain / same medium', 'Different strain / different medium')


def read_csv(path: Path) -> list[dict]:
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f'No rows for {path}')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def labels_for(names: list[str], metadata: dict) -> dict[str, str]:
    """Retain distinguishing tokens; stable suffixes resolve remaining collisions."""
    result, used = {}, set()
    for name in sorted(names):
        m = metadata[name]
        tokens = Path(name).stem.split()
        remainder = [t for t in tokens if t.casefold() not in (m['strain'].casefold(), m['medium'].casefold())
                     and not re.fullmatch(r'\d+h|x\d+', t, re.IGNORECASE)]
        base = '-'.join([m['strain'], m['medium'], *remainder])
        label, suffix = base, 2
        while label in used:
            label = f'{base}-{suffix}'
            suffix += 1
        result[name] = label
        used.add(label)
    return result


def build_tables(analysis: Path, metadata_path: Path, output: Path) -> list[Path]:
    metadata = {}
    for row in read_csv(metadata_path):
        name = row['filename']
        if name in metadata or not row['strain'].strip() or not row['medium'].strip():
            raise ValueError(f'Duplicate or incomplete metadata: {name}')
        metadata[name] = row
    paths = sorted(analysis.glob('fold_*/image_pair_influence.csv'))
    if not paths:
        raise ValueError('No fold image-pair tables found')
    pairs, seen = [], set()
    for path in paths:
        expected_fold = int(path.parent.name.removeprefix('fold_'))
        for row in read_csv(path):
            fold = int(row['fold'])
            train, val = row['training_source_id'], row['validation_source_id']
            key = (fold, train, val)
            score = float(row['mean_influence'])
            if fold != expected_fold or key in seen or not math.isfinite(score):
                raise ValueError(f'Invalid or duplicate pair: {key}')
            if train not in metadata or val not in metadata:
                raise ValueError(f'Missing metadata: {key}')
            seen.add(key)
            pairs.append(dict(fold=fold, training_source_id=train, validation_source_id=val,
                              mean_influence=score, patch_pair_count=int(row['patch_pair_count'])))
    names = sorted({r[k] for r in pairs for k in ('training_source_id', 'validation_source_id')})
    labels = labels_for(names, metadata)
    order = lambda name: (metadata[name]['strain'], metadata[name]['medium'], name)
    folds = sorted({r['fold'] for r in pairs})
    for fold in folds:
        rows = [r for r in pairs if r['fold'] == fold]
        train = {r['training_source_id'] for r in rows}
        val = {r['validation_source_id'] for r in rows}
        if train & val or len(rows) != len(train) * len(val):
            raise ValueError(f'Incomplete or overlapping fold {fold}')
        lookup = {(r['training_source_id'], r['validation_source_id']): r['mean_influence'] for r in rows}
        write_csv(output / f'matrix_fold_{fold}.csv', [dict(training_source_id=t,
                  **{v: lookup[t, v] for v in sorted(val, key=order)}) for t in sorted(train, key=order)])
    by_image_fold = defaultdict(list)
    by_reference = defaultdict(list)
    for row in pairs:
        t, v = row['training_source_id'], row['validation_source_id']
        for prefix, name in [('training', t), ('validation', v)]:
            row.update({f'{prefix}_label': labels[name], f'{prefix}_strain': metadata[name]['strain'],
                        f'{prefix}_medium': metadata[name]['medium']})
        category = (0 if metadata[t]['strain'] == metadata[v]['strain'] else 2) + (0 if metadata[t]['medium'] == metadata[v]['medium'] else 1)
        row['category'] = CATEGORIES[category]
        by_image_fold[t, row['fold']].append(row['mean_influence'])
        by_reference[row['fold'], v].append(row)
    source_summary = read_csv(analysis / 'image_influence_summary.csv')
    summary = {r['training_source_id']: r for r in source_summary}
    if len(summary) != len(source_summary) or set(summary) != {t for t, _ in by_image_fold}:
        raise ValueError('Image summary membership mismatch')
    ranking = []
    for name, saved in summary.items():
        values = [st.fmean(scores) for (t, _), scores in by_image_fold.items() if t == name]
        mean, std = st.fmean(values), st.pstdev(values)
        if (not math.isclose(mean, float(saved['mean_influence']), rel_tol=1e-6, abs_tol=1e-12)
            or not math.isclose(std, float(saved['std_influence']), rel_tol=1e-6, abs_tol=1e-12)
            or len(values) != int(saved['contributing_folds'])):
            raise ValueError(f'Summary disagrees with fold pairs: {name}')
        ranking.append(dict(filename=name, label=labels[name], strain=metadata[name]['strain'],
                            medium=metadata[name]['medium'], mean_influence=mean,
                            std_influence=std, contributing_folds=len(values)))
    ranking.sort(key=lambda r: (-r['mean_influence'], r['filename']))
    for i, row in enumerate(ranking, 1):
        row['rank'] = i
    conditions = []
    for (fold, name), rows in sorted(by_reference.items()):
        scale = st.fmean(abs(r['mean_influence']) for r in rows)
        for category in CATEGORIES:
            scores = [r['mean_influence'] for r in rows if r['category'] == category]
            conditions.append(dict(fold=fold, validation_source_id=name, label=labels[name],
                category=category, pair_count=len(scores), mean_absolute_influence=scale,
                raw_mean=st.fmean(scores) if scores else '',
                normalized_mean=st.fmean(scores) / scale if scores and scale else ''))
    summaries = []
    for category in CATEGORIES:
        rows = [r for r in conditions if r['category'] == category]
        valid = [r for r in rows if r['normalized_mean'] != '']
        fold_means = [st.fmean(r['normalized_mean'] for r in valid if r['fold'] == f)
                      for f in folds if any(r['fold'] == f for r in valid)]
        summaries.append(dict(category=category, normalized_mean=st.fmean(fold_means) if fold_means else '',
            fold_count=len(fold_means), valid_image_count=len(valid), pair_count=sum(r['pair_count'] for r in rows),
            missing_category_count=sum(r['pair_count'] == 0 for r in rows),
            zero_reference_count=sum(r['mean_absolute_influence'] == 0 for r in rows)))
    write_csv(output / 'image_ranking.csv', ranking)
    write_csv(output / 'image_labels.csv', [dict(filename=n, label=labels[n], strain=metadata[n]['strain'], medium=metadata[n]['medium']) for n in sorted(names, key=order)])
    write_csv(output / 'image_pairs.csv', pairs)
    write_csv(output / 'condition_by_validation.csv', conditions)
    write_csv(output / 'condition_summary.csv', summaries)
    return [metadata_path, analysis / 'image_influence_summary.csv', *paths]
