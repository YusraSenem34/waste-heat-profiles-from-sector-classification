"""
Export the data and the TF-IDF + linear SVM predictions as Excel files for manual checking.

Run from the repository folder:
    python tools/manual_check/export_for_excel.py              # dataset + PfA test + VAL predictions
    python tools/manual_check/export_for_excel.py --no-val     # without the VAL sheet

VAL predictions are read from results/04_nace_models_division/baseline/val_predictions_I3.csv
(saved by notebook 04); only if that file is missing, the SVM is trained once more (~10-15 min).

Output folder: data/manual_check/excel_export/
  1_dataset_all.xlsx           one row per company (training pool + PfA test set), with scraped text
  2_svm_predictions_I3.xlsx    sheets: summary, VAL, PfA_test

Notes
- Excel allows max 32,767 characters per cell. The website text is shortened to the first
  --words words (default 300) so the file stays small enough to open. Use --words 2000 to see
  exactly what the model saw (file gets large).
- VAL = 20 % of the training pool held out (split by website, seed 42), predicted by a model trained
  on the other 80 % (same split as in notebook 04).
  PfA_test = the PfA test set, predicted by the model trained on the whole training pool.
- The files contain company names: keep them private (do not commit them to Git).
"""
import argparse
import re
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
PROCESSED = REPO / "data" / "processed"
RES_BASE = REPO / "results" / "04_nace_models_division" / "baseline"
MANUAL = REPO / "data" / "manual_check"           # outputs with company names: never in Git

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

from nace_common import SEED, load_data, section
from nace_baseline import vectorizers

ILLEGAL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")   # characters Excel cannot store


def clean(s, max_words=None):
    if not isinstance(s, str):
        return s
    if max_words:
        s = " ".join(s.split()[:max_words])
    return ILLEGAL.sub(" ", s)[:32000]


def predict(tr, te, inp="I3"):
    """Train TF-IDF + linear SVM on tr, return the 3 best divisions and the score margin for te."""
    vecs = vectorizers()
    Xtr = hstack([v.fit_transform(tr[inp]) for v in vecs]).tocsr()
    Xte = hstack([v.transform(te[inp]) for v in vecs]).tocsr()
    svm = LinearSVC(C=0.5, class_weight="balanced", random_state=SEED).fit(Xtr, tr["label"])
    s = svm.decision_function(Xte)
    order = np.argsort(-s, axis=1)[:, :3]
    top = svm.classes_[order]
    srt = np.take_along_axis(s, order, axis=1)
    return top, srt[:, 0], srt[:, 0] - srt[:, 1]


def table(te, top, score1=None, margin=None, words=300):
    p = te[["company_key", "name", "website", "label"]].rename(columns={"label": "true_division"}).copy()
    p["true_section"] = p["true_division"].map(section)
    p[["pred_1", "pred_2", "pred_3"]] = top
    p["pred_section"] = p["pred_1"].map(section)
    p["correct_top1"] = p["pred_1"] == p["true_division"]
    p["correct_top3"] = (top == p[["true_division"]].to_numpy()).any(axis=1)
    p["same_section"] = p["pred_section"] == p["true_section"]
    if score1 is not None:
        p["svm_score_pred_1"] = np.round(score1, 3)
        p["margin_to_pred_2"] = np.round(margin, 3)   # small margin = model unsure between 1st and 2nd
    p["has_website_text"] = te["has_web"].to_numpy()
    p["has_business_purpose"] = te["has_reg"].to_numpy()
    p["business_purpose"] = te["hr_objective"].map(clean).to_numpy()
    p["website_text_start"] = te["web_text"].where(te["has_web"], "").map(lambda t: clean(t, words)).to_numpy()
    return p


def summary(sheets):
    rows = []
    for name, p in sheets.items():
        rows.append({"sheet": name, "companies": len(p), "top-1 accuracy": round(p["correct_top1"].mean(), 3),
                     "top-3 accuracy": round(p["correct_top3"].mean(), 3),
                     "pred_1 in correct section": round(p["same_section"].mean(), 3)})
    return pd.DataFrame(rows)


def write_xlsx(path, sheets):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            df.to_excel(xw, sheet_name=name, index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "B2"                     # keep header row and first column visible
            ws.auto_filter.ref = ws.dimensions         # filter buttons in the header row
            for col in ws.columns:
                width = min(60, max(10, max(len(str(c.value or ""))  for c in list(col)[:200]) + 2))
                ws.column_dimensions[col[0].column_letter].width = width
    print("written", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--web-text", default=str(PROCESSED))
    ap.add_argument("--results", default=str(RES_BASE))
    ap.add_argument("--out", default=str(MANUAL / "excel_export"))
    ap.add_argument("--words", type=int, default=300, help="words of website text shown in Excel")
    ap.add_argument("--no-val", action="store_true", help="skip VAL predictions (no training)")
    a = ap.parse_args()
    web, res, out = Path(a.web_text), Path(a.results), Path(a.out)
    out.mkdir(exist_ok=True)

    # ---------- 1) dataset ----------
    raw_tr = pd.read_parquet(web / "training_pool_relaxed_web.parquet")
    raw_te = pd.read_parquet(web / "pfa_test_labelled_web.parquet")
    train, test, _ = load_data(web / "training_pool_relaxed_web.parquet",
                               web / "pfa_test_labelled_web.parquet", level="division")
    raw_tr["set"], raw_te["set"] = "training pool", "PfA test set"
    raw_tr["used_by_models"] = raw_tr["company_key"].isin(set(train["company_key"]))
    raw_te["used_by_models"] = True
    d = pd.concat([raw_tr, raw_te], ignore_index=True)
    d["section"] = d["division"].map(section)
    d["website_text_start"] = d["web_text"].where(d["web_ok"].fillna(False), "").map(lambda t: clean(t, a.words))
    d["web_pages"] = d["web_pages"].astype(str).map(clean)
    d["hr_objective"] = d["hr_objective"].map(clean)
    cols = ["set", "used_by_models", "company_key", "name", "website", "wz_label", "division", "section",
            "strict", "relaxed", "web_ok", "web_lang", "web_n_pages", "web_n_words", "web_site_shared",
            "web_name_match", "hr_objective", "website_text_start", "web_pages"]
    d = d[[c for c in cols if c in d.columns]]
    write_xlsx(out / "1_dataset_all.xlsx", {"companies": d})

    # ---------- 2) SVM predictions (input I3) ----------
    sheets = {}
    te = test[test["I3"].str.len() > 0].reset_index(drop=True)
    npz = res / "pfa_scores_I3.npz"
    if npz.exists():                                   # saved by notebook 04, section 6 (with scores)
        z = np.load(npz, allow_pickle=True)
        if list(z["company_key"]) == list(te["company_key"]):
            s, cl = z["scores"], z["classes"]
            order = np.argsort(-s, axis=1)[:, :3]
            srt = np.take_along_axis(s, order, axis=1)
            sheets["PfA_test"] = table(te, cl[order], srt[:, 0], srt[:, 0] - srt[:, 1], a.words)
    if "PfA_test" not in sheets:                       # saved by the baseline (no scores)
        p = pd.read_csv(res / "pfa_predictions_I3.csv", dtype=str).set_index("company_key")
        top = p.loc[te["company_key"], ["pred_1", "pred_2", "pred_3"]].to_numpy()
        sheets["PfA_test"] = table(te, top, words=a.words)
    print("PfA test predictions:", len(sheets["PfA_test"]))

    groups = train["website"].fillna("nosite_" + train["company_key"])
    val_file = res / "val_predictions_I3.csv"
    if not a.no_val and val_file.exists():             # saved by notebook 04 (no training needed)
        tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(train, groups=groups))
        va = train.iloc[va_i]
        va = va[va["I3"].str.len() > 0].reset_index(drop=True)
        p = pd.read_csv(val_file, dtype=str).set_index("company_key")
        sheets["VAL"] = table(va, p.loc[va["company_key"], ["pred_1", "pred_2", "pred_3"]].to_numpy(), words=a.words)
    elif not a.no_val:
        tr_i, va_i = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(train, groups=groups))
        tr, va = train.iloc[tr_i], train.iloc[va_i]
        tr, va = tr[tr["I3"].str.len() > 0], va[va["I3"].str.len() > 0].reset_index(drop=True)
        print("training for VAL predictions ...", flush=True)
        sheets["VAL"] = table(va, *predict(tr, va), words=a.words)
    order = [k for k in ("VAL", "PfA_test") if k in sheets]
    sheets = {k: sheets[k] for k in order}
    write_xlsx(out / "2_svm_predictions_I3.xlsx", {"summary": summary(sheets), **sheets})


if __name__ == "__main__":
    main()
