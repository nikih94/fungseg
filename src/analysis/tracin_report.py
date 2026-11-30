"""Build CSV-first publication figures from completed TracIn analyses."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .tracin_reporting.tables import CATEGORIES, build_tables
from .tracin_reporting.plots import render


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir', type=Path, required=True)
    parser.add_argument('--metadata-csv', type=Path, default=Path('data/image_splits.csv'))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--plots-only', action='store_true')
    args = parser.parse_args()
    output = args.output_dir or args.analysis_dir / 'report'
    if not args.plots_only:
        sources = build_tables(args.analysis_dir, args.metadata_csv, output / 'tables')
        provenance = dict(version=1, source_sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
            categories=CATEGORIES, score='Mean patch-pair influence; equal validation-image and fold weighting',
            variability='Population standard deviation across contributing folds; not a confidence interval',
            normalization='Divide pairs by mean absolute pair influence for each validation image; zero denominators are missing',
            condition_summary='Mean within reference/category, then within fold, then equal mean across available folds',
            labels='Strain-medium plus filename tokens excluding time/magnification; sorted collision suffixes',
            plotting=dict(width_inches=7.09, font_points=8, dpi=300, formats=['pdf', 'svg', 'png'],
                          heatmap='Shared symmetric linear scale, full absolute maximum', jitter_seed=42),
            interpretation='Descriptive gradient alignment, not causal retraining effects')
        (output / 'provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
    render(output / 'tables', output / 'figures')
    print(f'Report: {output}')


if __name__ == '__main__':
    main()
