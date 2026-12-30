"""
Analyse the filled hand-check files.

Run from the repository folder (files in data/manual_check/handcheck/):
  python tools/manual_check/analyse_handcheck.py
  python tools/manual_check/analyse_handcheck.py --second data/manual_check/handcheck/handcheck_second_coder.xlsx

Reports, separately for the random training and random PfA test samples:
  - label accuracy at division level: share 'correct' among decided rows, with a 95% Wilson interval
  - share 'correct or ambiguous'
  - blind agreement: your own division (step 1) = MaStR division
  - the wrong labels (MaStR division -> correct division)
and, if the second coder file is given, the agreement between the two coders (Cohen's kappa).
The targeted 24/25 rows are reported separately and are NOT part of the accuracy estimate.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def div(x):
    s = str(x).strip().split(".")[0] if pd.notna(x) else ""
    return s.zfill(2) if s.isdigit() else ""


def main():
    ap = argparse.ArgumentParser()
    hc = Path(__file__).resolve().parents[2] / "data" / "manual_check" / "handcheck"
    ap.add_argument("--main", default=str(hc / "handcheck_sample.xlsx"))
    ap.add_argument("--second")
    ap.add_argument("--out", default=str(hc / "handcheck_results.md"))
    a = ap.parse_args()

    m = pd.read_excel(a.main, sheet_name="sample", dtype=str)
    m["my_div"], m["mastr_div"] = m["my_division"].map(div), m["mastr_division"].map(div)
    m["verdict"] = m["verdict"].fillna("").str.strip().str.lower()
    lines = ["# Hand-check results", ""]
    filled = (m["verdict"] != "").sum()
    lines.append(f"Rows with a verdict: {filled} of {len(m)}")
    lines.append("")
    for part in ("random_train", "random_test", "targeted"):
        d = m[m["part"] == part]
        if d.empty:
            continue
        dec = d[d["verdict"].isin(["correct", "wrong", "ambiguous"])]
        k, n = (dec["verdict"] == "correct").sum(), len(dec)
        lo, hi = wilson(k, n)
        ka = dec["verdict"].isin(["correct", "ambiguous"]).sum()
        blind = d[(d["my_div"] != "")]
        lines += [f"## {part} ({len(d)} companies)" + ("  — not used for the accuracy estimate" if part == "targeted" else ""), "",
                  "| | value |", "|---|---|",
                  f"| verdicts: correct / wrong / ambiguous / cannot decide | "
                  f"{(d.verdict == 'correct').sum()} / {(d.verdict == 'wrong').sum()} / {(d.verdict == 'ambiguous').sum()} / "
                  f"{(d.verdict == 'cannot decide').sum()} |",
                  f"| **label accuracy (correct among decided)** | **{k}/{n} = {k / n:.1%}** (95% Wilson interval {lo:.1%}–{hi:.1%}) |" if n else "| label accuracy | – |",
                  f"| correct or ambiguous | {ka}/{n} = {ka / n:.1%} |" if n else "| correct or ambiguous | – |",
                  f"| blind agreement (own division = MaStR division) | {(blind.my_div == blind.mastr_div).sum()}/{len(blind)}"
                  + (f" = {(blind.my_div == blind.mastr_div).mean():.1%}" if len(blind) else "") + " |", ""]
        wrong = d[d["verdict"] == "wrong"]
        if len(wrong):
            w = wrong.assign(correct=wrong["correct_division"].map(div)).groupby(["mastr_div", "correct"]).size() \
                     .sort_values(ascending=False).rename("companies").reset_index()
            lines += ["Wrong labels (MaStR division -> correct division):", "", w.to_markdown(index=False), ""]
    if a.second:
        s2 = pd.read_excel(a.second, sheet_name="sample", dtype=str)
        s2["div2"] = s2["my_division"].map(div)
        j = m.merge(s2[["sample_id", "div2"]], on="sample_id")
        j = j[(j["my_div"] != "") & (j["div2"] != "")]
        if len(j):
            agree = (j["my_div"] == j["div2"]).mean()
            kappa = cohen_kappa_score(j["my_div"], j["div2"])
            lines += ["## Agreement between the two coders (division chosen blind)", "",
                      f"- companies coded by both: {len(j)}",
                      f"- same division: {agree:.1%}",
                      f"- Cohen's kappa: {kappa:.2f}", ""]
    open(a.out, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
