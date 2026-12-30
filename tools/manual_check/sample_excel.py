"""
Draw a random sample from the SVM prediction file for manual checking.
Uses the file written by export_for_excel.py, so no training is needed.

    python tools/manual_check/sample_excel.py              # 100 random companies from VAL + 100 from PfA_test
    python tools/manual_check/sample_excel.py --n 75       # 75 per sheet
    python tools/manual_check/sample_excel.py --seed 7     # a different (but again reproducible) sample

Output: data/manual_check/excel_export/3_sample_for_checking.xlsx
  sheets: VAL_sample, PfA_test_sample, how_to_check
Same --seed -> same sample every time (write the seed in the thesis).
"""
import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
CHECK_COLS = {
    "check_true_label_ok": "Is the MaStR label (true_division) right for this company? yes / no / unsure",
    "check_pred_1_ok": "Is the model's 1st guess (pred_1) also a correct division for this company? yes / no / unsure",
    "check_comment": "free text, e.g. which division you think is right, or why the text is not enough",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(REPO / "data" / "manual_check" / "excel_export" / "2_svm_predictions_I3.xlsx"))
    ap.add_argument("--n", type=int, default=100, help="companies per sheet")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    src = Path(a.file)
    sheets = pd.read_excel(src, sheet_name=None, dtype={"true_division": str, "pred_1": str,
                                                         "pred_2": str, "pred_3": str})
    out = {}
    for name in ("VAL", "PfA_test"):
        if name not in sheets:
            print(f"sheet {name} not found in {src.name} (did you run export_for_excel.py with --no-val?)")
            continue
        d = sheets[name]
        s = d.sample(n=min(a.n, len(d)), random_state=a.seed).reset_index(drop=True)
        s.insert(0, "row", range(1, len(s) + 1))
        for c in CHECK_COLS:
            s[c] = ""
        out[f"{name}_sample"] = s
        print(f"{name}: {len(s)} of {len(d)} companies, top-1 accuracy in sample "
              f"{s['correct_top1'].mean():.3f} (whole sheet {d['correct_top1'].mean():.3f})")

    info = pd.DataFrame({"column": list(CHECK_COLS), "what to fill in": list(CHECK_COLS.values())})
    info.loc[len(info)] = ["sample", f"simple random sample, {a.n} per sheet, seed {a.seed}, from {src.name}"]

    path = src.parent / "3_sample_for_checking.xlsx"
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in {**out, "how_to_check": info}.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "B2"
            ws.auto_filter.ref = ws.dimensions
            for col in ws.columns:
                w = min(60, max(10, max(len(str(c.value or "")) for c in col) + 2))
                ws.column_dimensions[col[0].column_letter].width = w
    print("written", path)


if __name__ == "__main__":
    main()
