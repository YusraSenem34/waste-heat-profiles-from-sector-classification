"""
Check that all data and result files are in the right place and can be opened.
Run from the repository folder:   python tools/check_setup.py
Only reads files; nothing is changed.
"""
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

NEEDED = {  # file -> which step / notebook needs it
    "data/raw/pfa_cleaned_geo.parquet": "step 02, notebook 01",
    "data/raw/geoextract/DE_is_industrial_full.parquet": "steps 02 and 05",
    "data/raw/geoextract/pfa_linked_full.parquet": "step 02",
    "data/interim/nace_labels/training_pool_relaxed.parquet": "steps 03-04, notebook 02",
    "data/interim/nace_labels/pfa_test_labelled.parquet": "steps 03-04, notebook 02",
    "data/interim/nace_labels/report.md": "notebook 02",
    "data/interim/scraping/pages.jsonl": "step 04, notebook 03",
    "data/interim/scraping/errors.tsv": "notebook 03",
    "data/processed/training_pool_relaxed_web.parquet": "notebooks 04, 05",
    "data/processed/pfa_test_labelled_web.parquet": "notebooks 04, 05",
    "data/processed/web_text_summary.md": "notebook 03",
    "data/processed/tabular_features.parquet": "notebook 05",
    "results/04_nace_models_division/autogluon/results_division_I3_medium_quality_1800s.csv": "notebooks 04, 05",
    "results/04_nace_models_division/autogluon/results_division_I3_medium_quality_1800s_LR.csv": "notebooks 04, 05",
    ".env": "step 01 only (download)",
}
OPTIONAL_DIRS = {
    "models/04_nace_models_division/autogluon": "notebook 04, section 6 (AutoGluon PR curves)",
    "models/05_autogluon_features": "notebook 05, section 6 (only on the cluster)",
    "results/05_autogluon_features": "notebook 05 (copied from the cluster)",
}

problems = 0
for rel, used_by in NEEDED.items():
    p = REPO / rel
    if not p.exists():
        print(f"MISSING  {rel:85s} ({used_by})")
        problems += 1
        continue
    try:
        if p.suffix == ".parquet":
            info = f"{len(pd.read_parquet(p)):,} rows"
        elif p.suffix == ".csv":
            info = f"{len(pd.read_csv(p)):,} rows"
        else:
            info = f"{p.stat().st_size / 1e6:.2f} MB"
        print(f"ok       {rel:85s} {info}")
    except Exception as e:                        # file exists but cannot be read
        print(f"BROKEN   {rel:85s} {e.__class__.__name__}: {e}")
        problems += 1

print()
for rel, used_by in OPTIONAL_DIRS.items():
    p = REPO / rel
    n = len(list(p.iterdir())) if p.is_dir() else 0
    print(f"{'ok' if n else 'empty':8s} {rel:85s} {n} entries  ({used_by})")

print("\nAll needed files are there and readable." if problems == 0 else f"\n{problems} problem(s), see above.")
