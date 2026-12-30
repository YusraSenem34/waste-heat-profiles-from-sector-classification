"""
Draw a reproducible sample of companies for checking the MaStR WZ 2025 labels by hand.

The sample has three parts:
  random_train  random companies from the training data actually used by the models (after the
                leakage rule and "one company per website"; only companies with some text = input I3)
  random_test   random companies from the PfA test set (with some text = input I3)
  targeted      extra PfA test companies the baseline confused between divisions 24 and 25
                (NOT used for the label-accuracy estimate, only to understand this error)
About 30 rows of the random parts are marked for a SECOND person (agreement check).

Blind coding: the checker first writes down her own division from the website / business purpose,
and only then opens the hidden MaStR columns and gives a verdict. Model predictions are not shown.

Run from the repository folder (defaults: data/processed/*_web.parquet, the baseline predictions
in results/04_nace_models_division/baseline/, output data/manual_check/handcheck/):
  python tools/manual_check/make_handcheck_sample.py
"""
import argparse, os
import numpy as np, pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
PROCESSED = REPO / "data" / "processed"
RES_BASE = REPO / "results" / "04_nace_models_division" / "baseline"
MANUAL = REPO / "data" / "manual_check"           # outputs with company names: never in Git
from nace_common import load_data, section

SEED = 2026
VERDICTS = ["correct", "wrong", "ambiguous", "cannot decide"]
SOURCES = ["website", "business purpose", "website + purpose", "other public source", "none"]

RULES = [
    ("Goal", "Measure how often the MaStR WZ 2025 label is right. Your result is the main evidence for label quality in the thesis."),
    ("What is 'right'", "The label is right if its DIVISION (2 digits) matches the company's MAIN economic activity. "
     "Main activity = the activity that contributes most to value added (NACE principle). If that cannot be judged, "
     "use the activity the company presents as its core business (first / most prominent on its website)."),
    ("Step 1 (blind)", "Open the website (column 'website') and read the business purpose and the website excerpt. "
     "Decide the main activity and write the 2-digit division in 'my_division' (group in 'my_group' if you are sure). "
     "Do NOT look at the MaStR columns yet: they are hidden (grouped) on purpose."),
    ("Step 2 (reveal)", "Only after step 1: click the [+] above the hidden columns to show the MaStR label. "
     "Then fill 'verdict', and 'correct_division' if the label is wrong."),
    ("Verdict: correct", "MaStR division = main activity division."),
    ("Verdict: wrong", "MaStR division describes another activity than the main one. Write the right division in 'correct_division'."),
    ("Verdict: ambiguous", "The company has two or more substantial activities; the MaStR division is one of them but not clearly the main one "
     "(e.g. casting AND machining metal: 24 vs 25)."),
    ("Verdict: cannot decide", "Not enough information (no working website, only a town or group website, no purpose text, nothing found)."),
    ("Special cases", "Production beats trade if the company makes the goods it sells. Energy project companies (solar/wind/biogas park GmbH) -> 35. "
     "A pure holding or head office of a group -> code it as such (64 / 70), even if the group is industrial. "
     "A town or municipal website instead of the company's own -> use name and purpose; if still unclear: 'cannot decide'."),
    ("Sources", "Use only public information: the company website, the business purpose, the company's own pages elsewhere (e.g. Wikipedia). "
     "If you use a source other than the website / purpose, paste its address into 'comment'."),
    ("Time", "About 3-5 minutes per company. Do not spend longer: choose 'cannot decide' instead."),
    ("Second person", "Rows with double_check = yes are also in handcheck_second_coder.xlsx. The second person codes them WITHOUT seeing your answers."),
    ("Lists", "Sheet 'wz2025_list' lists all WZ 2025 divisions and groups (German names from the MaStR data)."),
]


def excerpt(t, n=800):
    return (t[:n] + " ...") if isinstance(t, str) and len(t) > n else (t or "")


def write_sheet(ws, df, hidden_cols, input_cols, dropdowns):
    ws.append(list(df.columns))
    for row in df.itertuples(index=False):
        ws.append(list(row))
    head_fill = PatternFill("solid", fgColor="1F5FAD")
    in_fill = PatternFill("solid", fgColor="FFF4CC")
    hid_fill = PatternFill("solid", fgColor="E8E8E8")
    widths = {"company_name": 34, "legal_name": 30, "website": 30, "business_purpose": 50, "website_excerpt": 70,
              "comment": 40, "mastr_group_name": 40, "mastr_division_name": 40}
    for j, col in enumerate(df.columns, start=1):
        c = ws.cell(row=1, column=j)
        c.font = Font(bold=True, color="FFFFFF"); c.fill = head_fill
        c.alignment = Alignment(wrap_text=True, vertical="top")
        L = get_column_letter(j)
        ws.column_dimensions[L].width = widths.get(col, 14)
        for i in range(2, len(df) + 2):
            cell = ws.cell(row=i, column=j)
            cell.alignment = Alignment(wrap_text=True, vertical="top")
            if col in input_cols:
                cell.fill = in_fill
            if col in hidden_cols:
                cell.fill = hid_fill
        if col == "website":
            for i in range(2, len(df) + 2):
                cell = ws.cell(row=i, column=j)
                if isinstance(cell.value, str) and cell.value.startswith("http"):
                    cell.hyperlink = cell.value; cell.font = Font(color="0563C1", underline="single")
        if col in hidden_cols:
            ws.column_dimensions[L].outlineLevel = 1
            ws.column_dimensions[L].hidden = True
    for col, options in dropdowns.items():
        if col in df.columns:
            j = list(df.columns).index(col) + 1
            L = get_column_letter(j)
            dv = DataValidation(type="list", formula1='"' + ",".join(options) + '"', allow_blank=True)
            ws.add_data_validation(dv); dv.add(f"{L}2:{L}{len(df) + 1}")
    ws.freeze_panes = "C2"
    for i in range(2, len(df) + 2):
        ws.row_dimensions[i].height = 90


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default=str(PROCESSED / "training_pool_relaxed_web.parquet"))
    ap.add_argument("--test", default=str(PROCESSED / "pfa_test_labelled_web.parquet"))
    ap.add_argument("--pred", default=str(RES_BASE / "pfa_predictions_I3.csv"),
                    help="baseline predictions for the PfA test set (for the targeted 24/25 rows)")
    ap.add_argument("--names", default=str(Path(__file__).resolve().parent / "wz2025_names.csv"))
    ap.add_argument("--out", default=str(MANUAL / "handcheck"))
    ap.add_argument("--n-train", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=50)
    ap.add_argument("--n-targeted", type=int, default=20)
    ap.add_argument("--n-double", type=int, default=30)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    train, test, _ = load_data(a.train, a.test, level="division", verbose=False)
    names = pd.read_csv(a.names, dtype=str)
    gname = dict(zip(names["wz_group"], names["group_name_de"]))
    dname = dict(zip(names["division"], names["division_name_de"]))

    pool_tr = train[train["I3"].str.len() > 0]
    pool_te = test[test["I3"].str.len() > 0]
    s_tr = pool_tr.sample(n=min(a.n_train, len(pool_tr)), random_state=SEED).assign(part="random_train")
    s_te = pool_te.sample(n=min(a.n_test, len(pool_te)), random_state=SEED).assign(part="random_test")
    parts = [s_tr, s_te]

    if a.pred and os.path.exists(a.pred):
        p = pd.read_csv(a.pred, dtype=str)
        p["label"], p["pred_1"] = p["label"].str.zfill(2), p["pred_1"].str.zfill(2)
        conf = p[(p["label"] != p["pred_1"]) & p["label"].isin(["24", "25"]) & p["pred_1"].isin(["24", "25"])]
        conf = conf[~conf["company_key"].isin(s_te["company_key"])]
        tgt = pool_te[pool_te["company_key"].isin(conf["company_key"])]
        tgt = tgt.sample(n=min(a.n_targeted, len(tgt)), random_state=SEED).assign(part="targeted")
        parts.append(tgt)
    s = pd.concat(parts, ignore_index=True)

    rng = np.random.default_rng(SEED)
    rand_idx = s.index[s["part"].str.startswith("random")]
    dbl = set(rng.choice(rand_idx, size=min(a.n_double, len(rand_idx)), replace=False))
    s = s.sample(frac=1, random_state=SEED).reset_index()          # mix the parts, keep original row id
    s["double_check"] = np.where(s["index"].isin(dbl), "yes", "")
    s["sample_id"] = [f"HC{i + 1:03d}" for i in range(len(s))]

    grp = s["wz_label"].astype(str)
    sheet = pd.DataFrame({
        "sample_id": s["sample_id"], "part": s["part"], "double_check": s["double_check"],
        "company_name": s["name"], "legal_name": s.get("legal_name", ""),
        "website": s["website"].fillna(""),
        "business_purpose": s["hr_objective"].fillna(""),
        "website_excerpt": s["web_text"].map(excerpt) if "web_text" in s else "",
        # blind coding (fill first)
        "my_division": "", "my_group": "", "info_source": "",
        # MaStR label (hidden until step 2)
        "mastr_group": grp, "mastr_group_name": grp.map(gname).fillna(""),
        "mastr_division": grp.str[:2], "mastr_division_name": grp.str[:2].map(dname).fillna(""),
        # verdict (after reveal)
        "verdict": "", "correct_division": "", "comment": "",
        "company_key": s["company_key"],
    })
    hidden = ["mastr_group", "mastr_group_name", "mastr_division", "mastr_division_name"]
    inputs = ["my_division", "my_group", "info_source", "verdict", "correct_division", "comment"]
    drops = {"verdict": VERDICTS, "info_source": SOURCES}

    wb = Workbook()
    ws = wb.active; ws.title = "README"
    ws.append(["Hand-check of MaStR WZ 2025 labels", ""]); ws["A1"].font = Font(bold=True, size=14)
    ws.append([f"Sample: {len(s)} companies ({(s.part == 'random_train').sum()} random training, "
               f"{(s.part == 'random_test').sum()} random PfA test, {(s.part == 'targeted').sum()} targeted 24/25), "
               f"seed {SEED}. Yellow columns: fill in. Grey columns: hidden MaStR label.", ""])
    ws.append(["", ""])
    for k, v in RULES:
        ws.append([k, v])
    ws.column_dimensions["A"].width = 22; ws.column_dimensions["B"].width = 120
    for r in ws.iter_rows(min_row=4):
        r[0].font = Font(bold=True); r[1].alignment = Alignment(wrap_text=True, vertical="top")
    write_sheet(wb.create_sheet("sample"), sheet, hidden, inputs, drops)
    wl = wb.create_sheet("wz2025_list")
    wl.append(["wz_group", "group_name_de", "division", "division_name_de", "section_name_de"])
    for r in names.itertuples(index=False):
        wl.append(list(r))
    for L, wdt in zip("ABCDE", (10, 60, 10, 50, 40)):
        wl.column_dimensions[L].width = wdt
    wb.save(os.path.join(a.out, "handcheck_sample.xlsx"))

    # second coder: only the double-check rows, no first-coder answers, no MaStR label at all
    sec = sheet[sheet["double_check"] == "yes"].drop(columns=hidden + ["verdict", "correct_division"])
    wb2 = Workbook(); w2 = wb2.active; w2.title = "README"
    w2.append(["Second coder: for each company, decide the main economic activity and write the 2-digit WZ 2025 division "
               "in 'my_division'. Rules: see the main file's README (main activity = largest value added, otherwise the "
               "core business presented on the website). Do not look at the first coder's answers."])
    w2.column_dimensions["A"].width = 140; w2["A1"].alignment = Alignment(wrap_text=True)
    write_sheet(wb2.create_sheet("sample"), sec, [], ["my_division", "my_group", "info_source", "comment"],
                {"info_source": SOURCES})
    wl2 = wb2.create_sheet("wz2025_list")
    for r in wl.iter_rows(values_only=True):
        wl2.append(list(r))
    wb2.save(os.path.join(a.out, "handcheck_second_coder.xlsx"))

    # for the analysis only (not to be opened while coding): labels and model predictions
    meta = s[["sample_id", "part", "double_check", "company_key", "wz_label", "division"]].copy()
    if a.pred and os.path.exists(a.pred):
        meta = meta.merge(p[["company_key", "pred_1", "pred_2", "pred_3"]], on="company_key", how="left")
    meta.to_csv(os.path.join(a.out, "handcheck_meta_DO_NOT_OPEN_WHILE_CODING.csv"), index=False)
    print(s["part"].value_counts().to_string())
    print(f"double-check rows: {(s.double_check == 'yes').sum()}")
    print("written to", a.out)


if __name__ == "__main__":
    main()
