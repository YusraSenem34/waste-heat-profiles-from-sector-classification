"""Step 02 - build the labelled training pool and the PfA test set.

Which NACE/WZ labels can the geoextract data give the PfA companies?

Inputs (defaults; other paths as arguments):
  --cleaned   data/raw/pfa_cleaned_geo.parquet                 (output of the cleaning project)
  --pfa-full  data/raw/geoextract/pfa_linked_full.parquet       (step 01: companies linked to PfA)
  --ind-full  data/raw/geoextract/DE_is_industrial_full.parquet (step 01: all industrial companies)

Outputs (folder data/interim/nace_labels/, or --out):
  pfa_with_mastr_wz.parquet          every cleaned PfA row + link + MaStR WZ code + text fields
  mastr_labelled_industrial.parquet  all industrial companies with exactly one MaStR WZ code
  training_pool_relaxed.parquet      training candidates (not PfA): WZ code + website or text;
                                     column 'strict' marks those with website AND text
  pfa_test_labelled.parquet          PfA-linked companies with a WZ code (test set)
  report.md                          coverage, WZ code levels (MaStR: 3 digits only),
                                     step-by-step filter counts, balanced dataset sizes

Method, step by step (all deterministic, no model involved):
  1. Link cleaned PfA rows to geoextract companies through the PfA entries inside geoextract:
     a) exact key: normalised company name | site name | postal code
     b) otherwise: same postal code and company-name similarity >= 0.95 (difflib ratio)
  2. Take the WZ code from the MaStR records of the linked company. MaStR WZ codes are entered
     by the operator of the energy unit (Marktakteur) when registering, at WZ group level (3 digits).
     Keep only MaStR records whose operator name matches the PfA company (similarity >= 0.8),
     so that energy contractors operating a plant on someone else's site are not counted.
  3. Plausibility check of MaStR WZ codes against IED activities (Annex I of the IED) for
     companies that have both.

Run from the repository folder:
    python scripts/02_build_labels.py
"""
import argparse
import re
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
NAME_SIM_LINK = 0.95      # fuzzy link threshold (company name, same postal code)
NAME_SIM_OPERATOR = 0.80  # MaStR operator must have (nearly) the same name as the PfA company


def norm(s):
    return re.sub(r"[^0-9a-zäöüß]", "", str(s).lower()) if s is not None else ""


def sim(a, b):
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def single(v):
    return v[0] if isinstance(v, list) and len(v) == 1 else None


def link_pfa(cleaned, g):
    pot = pd.DataFrame([
        {"gid": gid, "firm": p["firmenname"], "site": p["standortname"], "plz": str(p["plz"]).strip()}
        for gid, lst in zip(g["id"], g["abwaerme"]) for a in lst for p in a["potentials"]])
    pot["k_site"] = pot.firm.map(norm) + "|" + pot.site.map(norm) + "|" + pot.plz
    sites = pot.drop_duplicates("k_site")
    c = cleaned.copy()
    c["k_site"] = (c.Company_Name.map(norm) + "|" + c.Site_Name.map(norm) + "|"
                   + c.Postal_Code.astype(str).str.strip())
    c["gid"] = c.k_site.map(sites.set_index("k_site").gid)
    c["link"] = np.where(c.gid.notna(), "exact", "none")

    by_plz = {k: v for k, v in sites.groupby("plz")}
    for _, r in c[c.gid.isna()].drop_duplicates("k_site").iterrows():
        cand = by_plz.get(str(r.Postal_Code).strip())
        if cand is None:
            continue
        scores = cand.firm.map(lambda f: sim(f, r.Company_Name))
        if scores.max() >= NAME_SIM_LINK:
            idx = c.k_site == r.k_site
            c.loc[idx, "gid"] = cand.gid.iloc[int(np.argmax(scores.values))]
            c.loc[idx, "link"] = "fuzzy"
    return c, pot


def mastr_records(table, id_col="id"):
    lst = table.column("mastr").combine_chunks()
    flat = pc.list_flatten(lst)
    m = pd.DataFrame({
        "row": pc.list_parent_indices(lst).to_numpy(),
        "wz": flat.field("mastr_wz_code").to_numpy(zero_copy_only=False),
        "operator": flat.field("name").to_numpy(zero_copy_only=False),
    })
    ids = table.column(id_col).to_pandas()
    m[id_col] = ids.iloc[m.row].values
    return m.dropna(subset=["wz"])


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    report = ["# NACE/WZ labels from the geoextract data", ""]

    # ---- PfA companies
    cleaned = pd.read_parquet(a.cleaned)
    gt = pq.read_table(a.pfa_full)
    g = gt.to_pandas()
    c, pot = link_pfa(cleaned, g)

    m = mastr_records(gt).merge(g[["id", "name"]], on="id")
    m["name_sim"] = [sim(x, y) for x, y in zip(m.operator, m.name)]
    same = m[m.name_sim >= NAME_SIM_OPERATOR].groupby("id").wz.agg(lambda s: sorted(set(s)))
    anyop = m.groupby("id").wz.agg(lambda s: sorted(set(s)))
    c["mastr_wz_any"] = c.gid.map(anyop)
    c["mastr_wz_same"] = c.gid.map(same)
    c["mastr_wz"] = c.mastr_wz_same.map(single)          # the label to use
    g["hr_objective_"] = g.hr_objective
    c = c.merge(g[["id", "hr_objective", "website", "legal_name"]].rename(columns={"id": "gid"}),
                on="gid", how="left")
    c["has_ied"] = c.gid.isin(g.loc[g.ied.notna(), "id"])

    report += ["## Coverage for the cleaned PfA data (tiers A-C)", "",
               "| | companies | rows | energy |", "|---|---|---|---|"]
    w = c[c.quality_tier.isin(["A", "B", "C"])]
    comp = w.groupby("company_id")
    e = w.annual_kwh_clean
    checks = {
        "linked to geoextract": w.gid.notna(),
        "MaStR WZ (any operator)": w.mastr_wz_any.notna(),
        "MaStR WZ, same company, one code": w.mastr_wz.notna(),
        "IED record": w.has_ied,
        "business purpose text": w.hr_objective.notna(),
        "website": w.website.notna(),
    }
    for label, mask in checks.items():
        nc = mask.groupby(w.company_id).any()
        report.append(f"| {label} | {nc.mean():.1%} ({nc.sum():,}) | {mask.mean():.1%} | "
                      f"{e[mask].sum() / e.sum():.1%} |")
    report += ["", f"Link method (rows): {c.link.value_counts().to_dict()}", ""]
    c.drop(columns=["k_site"]).to_parquet(out / "pfa_with_mastr_wz.parquet", index=False)

    # ---- all industrial companies: possible training data
    it = pq.read_table(a.ind_full, columns=["id", "name", "source", "business_type",
                                             "hr_objective", "website", "mastr", "ied"])
    mi = mastr_records(it)
    base = it.drop(["mastr", "ied"]).to_pandas()
    base["wz"] = base.id.map(mi.groupby("id").wz.agg(lambda s: sorted(set(s))))
    base["mastr_wz"] = base.wz.map(single)
    lab = base[base.mastr_wz.notna()].copy()
    lab["division"] = lab.mastr_wz.str[:2]
    lab["is_pfa"] = lab.source.str.contains("abwaerme")
    divs = lab.division.value_counts()
    manu = lab[lab.division.astype(int).between(10, 33)]
    report += ["## All industrial companies (possible training data)", "",
               f"- industrial companies: {len(base):,}",
               f"- with exactly one MaStR WZ code: {len(lab):,} (not in PfA: {(~lab.is_pfa).sum():,})",
               f"- of these with business purpose text: {lab.hr_objective.notna().sum():,}; "
               f"with website: {lab.website.notna().sum():,}",
               f"- manufacturing (divisions 10-33): {len(manu):,}; with purpose text: "
               f"{manu.hr_objective.notna().sum():,}",
               f"- divisions with at least 30 companies: {(divs >= 30).sum()} of {len(divs)}",
               f"- largest division: {divs.index[0]} with {divs.iloc[0]:,} ({divs.iloc[0] / len(lab):.0%})",
               ""]
    lab.drop(columns=["wz"]).to_parquet(out / "mastr_labelled_industrial.parquet", index=False)

    # ---- plausibility: MaStR WZ vs IED activity
    lst = it.column("ied").combine_chunks()
    ied = pd.DataFrame({"row": pc.list_parent_indices(lst).to_numpy(),
                        "act": pc.list_flatten(lst).field("ied_activity").to_numpy(zero_copy_only=False)}).dropna()
    ied["id"] = it.column("id").to_pandas().iloc[ied.row].values
    x = ied.merge(lab[["id", "division"]], on="id").drop_duplicates(["id", "act"])
    exp = [("1.1", "35 19 20 10 17 24"), ("1.", "19 35"), ("2.", "24 25 28 29 30 33"), ("3.", "23 08"),
           ("4.", "20 21 22 19"), ("5.", "38 37 39 35"), ("6.10", "16"), ("6.11", "37 38 20 21"),
           ("6.1", "17 16"), ("6.2", "13 15"), ("6.3", "13 15"), ("6.4", "10 11 01"), ("6.5", "10 38"),
           ("6.6", "01 10"), ("6.7", "22 25 20 18 29 31 16"), ("6.8", "20 23 27")]

    def expected(act):
        for prefix, divs_ in exp:
            if str(act).startswith(prefix):
                return set(divs_.split())
        return None
    x["exp"] = x.act.map(expected)
    x = x[x.exp.notna()]
    x["ok"] = [d in e_ for d, e_ in zip(x.division, x.exp)]
    report += ["## Plausibility of MaStR WZ codes (vs IED activity)", "",
               f"- companies with both: {x.id.nunique():,}",
               f"- WZ division fits the IED activity: {x.ok.mean():.1%}",
               "- the mapping IED activity -> expected WZ divisions is coarse and written by hand;",
               "  a hand-checked sample is still needed to estimate label accuracy.", ""]

    report += wz_levels(it)
    report += training_candidates(a.ind_full, out)

    (out / "report.md").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


def wz_levels(it):
    """How detailed are the MaStR WZ codes (2, 3 or 4 digits), and which WZ edition are they?"""
    flat = pc.list_flatten(it.column("mastr").combine_chunks())
    codes = pd.Series(flat.field("mastr_wz_code").to_numpy(zero_copy_only=False))
    sections = pd.Series(flat.field("mastr_wz_abschnitt").to_numpy(zero_copy_only=False)).dropna().unique()
    level = codes.map(lambda c: f"{len(re.sub(r'[^0-9]', '', c))} digits" if isinstance(c, str) else "no code")
    counts = level.value_counts()
    divisions = set(codes.dropna().str[:2])

    # Edition check from the data itself: WZ 2025 has a section V and re-defined sections J/K,
    # and it no longer has division 45 (trade and repair of motor vehicles).
    has_v = any(str(s).startswith("Abschnitt V") for s in sections)
    j_2025 = any("Medieninhalten" in str(s) for s in sections)
    no_45 = "45" not in divisions
    edition = "WZ 2025 (NACE Rev. 2.1)" if (has_v and j_2025 and no_45) else "unclear, check manually"

    lines = ["## WZ classification: edition and level of the MaStR codes", "",
             "WZ is the German version of the EU classification NACE; it is identical to NACE down to",
             "4 digits and adds a 5th German level (subclasses). Structure of both editions (Destatis):", "",
             "| level | digits | example (WZ 2025) | WZ 2008 = NACE Rev. 2 | WZ 2025 = NACE Rev. 2.1 |",
             "|---|---|---|---|---|",
             "| section | letter | C = Manufacturing | 21 (A-U) | 22 (A-V) |",
             "| division | 2 | 10 = Food products | 88 | 87 |",
             "| group | 3 | 10.5 = Dairy products | 272 | 287 |",
             "| class | 4 | 10.51 (a class within 10.5) | 615 | 651 |",
             "| subclass (Germany only) | 5 | 10.51.0 | 839 | 983 |", "",
             "WZ 2025 applies from 1 January 2025; official statistics switch step by step",
             "(e.g. structural business statistics from reporting year 2025, short-term statistics from 2028).", "",
             f"**Edition used in the MaStR data: {edition}.** Evidence from the data:",
             f"- section V (only in WZ 2025) present: {has_v}",
             f"- section J named 'Verlagswesen, Rundfunk ... Medieninhalten' (WZ 2025 name): {j_2025}",
             f"- division 45 (removed in WZ 2025) absent: {no_45}",
             f"- distinct group codes in the data: {codes.nunique()} of 287; distinct divisions: {len(divisions)} of 87",
             "- the MaStR regulation (MaStRV, annex A.2.3) asks for the main economic sector",
             "  'auf Ebene der NACE-Gruppe' (group level) and names no edition", "",
             "| level of the codes | MaStR records |", "|---|---|"]
    for lab_ in ("4 digits", "3 digits", "2 digits", "no code"):
        lines.append(f"| {lab_} | {counts.get(lab_, 0):,} |")
    lines += ["",
              "- All codes are at group level (3 digits). There are no 4-digit (class) codes;",
              "  2-digit divisions are the first two digits of each code.",
              "- So models can be trained and evaluated at 2 and 3 digits, not at 4.",
              "- Studies using WZ 2008 (e.g. older waste heat studies) need the official Destatis",
              "  correspondence table WZ 2008 <-> WZ 2025 before sector results can be compared.", ""]

    # Sections (letters) and their divisions, read from the data: each code has one section.
    sec = pd.DataFrame({
        "section": flat.field("mastr_wz_abschnitt").to_numpy(zero_copy_only=False),
        "code": codes}).dropna()
    sec["division"] = sec.code.str[:2]
    sec["letter"] = sec.section.str.extract(r"Abschnitt\s+([A-Z])", expand=False)
    sec["name"] = sec.section.str.replace(r"^Abschnitt\s+[A-Z]\s*[-–]\s*", "", regex=True)
    lines += ["### Sections (letters) and their divisions (WZ 2025, from the MaStR data)", "",
              "Structure: section (letter) -> division (2 digits) -> group (3 digits),",
              "e.g. C Manufacturing -> 10 Food products -> 10.5 Dairy products.", "",
              "| section | name (English) | name in MaStR (German, official) | divisions | "
              "divisions in data | MaStR records |",
              "|---|---|---|---|---|---|"]
    english = {"A": "Agriculture, forestry and fishing", "B": "Mining and quarrying",
               "C": "Manufacturing", "D": "Energy supply",
               "E": "Water supply; sewerage, waste management and remediation",
               "F": "Construction", "G": "Wholesale and retail trade", "H": "Transportation and storage",
               "I": "Accommodation and food service", "J": "Publishing, broadcasting, content production",
               "K": "Telecommunication, computer programming, IT services",
               "L": "Financial and insurance activities", "M": "Real estate activities",
               "N": "Professional, scientific and technical activities",
               "O": "Administrative and support service activities",
               "P": "Public administration and defence; social security", "Q": "Education",
               "R": "Human health and social work", "S": "Arts, sports and recreation",
               "T": "Other service activities", "U": "Activities of households",
               "V": "Extraterritorial organisations and bodies"}
    for letter, g in sec.groupby("letter"):
        divs = sorted(g.division.unique())
        rng = divs[0] if len(divs) == 1 else f"{divs[0]}-{divs[-1]}"
        lines.append(f"| {letter} | {english.get(letter, '')} | {g.name.iloc[0]} | {rng} | "
                     f"{len(divs)} | {len(g):,} |")
    lines += ["",
              "- The letter follows from the division (e.g. 10-33 is always C), so it needs no extra",
              "  labelling; it can be used as a coarser evaluation level or as the first step of a",
              "  hierarchical model, but never as an input feature (it is part of the answer).",
              "- Gaps in the numbering (e.g. no 04, 34, 44, 45, 48) are part of the classification;",
              "  division 45 was removed in WZ 2025.", ""]
    return lines


def training_candidates(ind_full, out):
    """Filter step by step: same-company WZ code, own verified website, proper purpose text."""
    cols = ["id", "name", "legal_name", "source", "hr_objective", "website", "website_kind",
            "website_verified", "register_match", "mastr"]
    t = pq.read_table(ind_full, columns=cols)
    lst = t.column("mastr").combine_chunks()
    fl = pc.list_flatten(lst)
    m = pd.DataFrame({"row": pc.list_parent_indices(lst).to_numpy(),
                      "wz": fl.field("mastr_wz_code").to_numpy(zero_copy_only=False),
                      "operator": fl.field("name").to_numpy(zero_copy_only=False),
                      "mid": fl.field("id").to_numpy(zero_copy_only=False)})
    # MaStR operator number (Marktakteur, "ABR...") identifies the company; "SEL..." is the site
    m["abr"] = m.mid.str.extract(r"(ABR\d+)", expand=False)
    all_abr = m.dropna(subset=["abr"]).groupby("row").abr.agg(lambda s: sorted(set(s)))
    m = m.dropna(subset=["wz"])
    b = t.drop(["mastr"]).to_pandas()
    m["cname"] = b.name.iloc[m.row].values
    m["lname"] = b.legal_name.iloc[m.row].values
    m["s"] = [max(sim(o, c) if c is not None else 0, sim(o, l) if l is not None else 0)
              for o, c, l in zip(m.operator, m.cname, m.lname)]
    ms = m[m.s >= NAME_SIM_OPERATOR]
    same = ms.groupby("row").wz.agg(lambda s: sorted(set(s)))
    b["wz_label"] = same.reindex(range(len(b))).map(single).values
    op = ms.dropna(subset=["abr"]).groupby("row").abr.first()
    b["operator_id"] = op.reindex(range(len(b))).values
    b["all_operator_ids"] = all_abr.reindex(range(len(b))).values
    # company key: operator number, otherwise the normalised legal name (or name)
    b["company_key"] = b.operator_id.where(b.operator_id.notna(),
                                           "name:" + b.legal_name.fillna(b.name).map(norm))
    b["division"] = b.wz_label.str[:2]
    b["is_pfa"] = b.source.fillna("").str.contains("abwaerme")
    b["website_ok"] = (b.website_kind == "own") & b.website_verified.isin(["name+plz", "name"])
    words = b.hr_objective.fillna("").str.split().str.len()
    b["text_ok"] = (b.hr_objective.notna() & (words >= 8)
                    & b.register_match.isin(["exact_hrb", "name_plz_street", "name_plz"]))
    b["strict"] = b.wz_label.notna() & b.website_ok & b.text_ok
    b["relaxed"] = b.wz_label.notna() & (b.website_ok | b.text_ok)

    lines = ["## Candidate training and test data", "",
             "Rules: (1) exactly one WZ code from MaStR records whose operator name matches the company",
             "(similarity >= 0.8 with name or legal name); (2) own website, checked against the company's",
             "legal notice (name, or name + postal code); (3) purpose text of at least 8 words from a",
             "reliable register match (register number, or name + postal code [+ street]).", "",
             "| step | training pool (not PfA) | PfA companies (test) |", "|---|---|---|"]
    tr_sites, te_sites = b[~b.is_pfa], b[b.is_pfa]
    n_sites_tr, n_sites_te = tr_sites.relaxed.sum(), (te_sites.wz_label.notna()).sum()

    # One row per company. The data has one row per SITE; a company with several sites
    # would otherwise appear several times (extra weight, and leakage between splits).
    def one_per_company(d):
        lab = d[d.wz_label.notna()]
        n_labels = lab.groupby("company_key").wz_label.nunique()
        conflicting = set(n_labels[n_labels > 1].index)          # different codes at different sites
        d = d[~d.company_key.isin(conflicting)]
        d = d.sort_values(["strict", "relaxed"], ascending=False)  # keep the best-documented site
        return d.drop_duplicates("company_key"), len(conflicting)

    te, conf_te = one_per_company(te_sites)
    te_keys = set(te.company_key)
    te_abr = {a for v in te_sites.all_operator_ids.dropna() for a in v}
    te_names = set(te_sites.legal_name.dropna().map(norm)) | set(te_sites.name.dropna().map(norm))
    overlap = (tr_sites.company_key.isin(te_keys)
               | tr_sites.all_operator_ids.map(lambda v: isinstance(v, (list, np.ndarray)) and bool(te_abr & set(v)))
               | tr_sites.legal_name.fillna(tr_sites.name).map(norm).isin(te_names))
    n_overlap = tr_sites[overlap & tr_sites.relaxed].company_key.nunique()
    tr, conf_tr = one_per_company(tr_sites[~overlap])
    steps = [("all industrial companies", lambda d: pd.Series(True, index=d.index)),
             ("+ WZ code from the same company", lambda d: d.wz_label.notna()),
             ("+ own, verified website", lambda d: d.wz_label.notna() & d.website_ok),
             ("+ purpose text (strict set)", lambda d: d.strict),
             ("WZ code + (website OR text) (relaxed set)", lambda d: d.relaxed)]
    for label, f in steps:
        lines.append(f"| {label} | {f(tr).sum():,} | {f(te).sum():,} |")
    lines += ["",
              "All counts above are companies (one row per company), not sites:",
              f"- training: {n_sites_tr:,} site rows in the relaxed set before de-duplication;",
              f"  {n_overlap:,} companies removed because they also appear in the PfA test set;",
              f"  {conf_tr:,} companies removed because their sites carry different WZ codes",
              f"- test: {n_sites_te:,} labelled PfA site rows; {conf_te:,} companies with conflicting codes removed",
              "- company key = MaStR operator number (ABR...), otherwise the normalised legal name", ""]

    desc = {"strict": "companies with BOTH a verified own website and a business purpose text",
            "relaxed": "companies with a verified own website OR a business purpose text"}
    for name in ("strict", "relaxed"):
        d = tr[tr[name]]
        vc = d.division.value_counts()
        manu = d[d.division.astype(int).between(10, 33)].division.value_counts()
        lines += [f"### {name.capitalize()} training set: {len(d):,} companies in {vc.size} divisions", "",
                  f"Contains {desc[name]}.", "",
                  "**How the companies are spread over the divisions**", "",
                  f"- {(vc >= 50).sum()} of the {vc.size} divisions have at least 50 companies, "
                  f"and {(vc >= 100).sum()} have at least 100 companies. "
                  f"The other {vc.size - (vc >= 50).sum()} divisions have fewer than 50 companies each.",
                  f"- Manufacturing (divisions 10–33): {manu.sum():,} companies; "
                  f"{(manu >= 50).sum()} manufacturing divisions have at least 50 companies.",
                  f"- The largest division is {vc.index[0]} with {vc.iloc[0]:,} companies "
                  f"({vc.iloc[0] / len(d):.0%} of this set).", "",
                  "**Size of a balanced training set** (so that no division dominates)", "",
                  "Rule: keep only divisions with at least 50 companies, and take at most N companies "
                  "from each division (randomly chosen; smaller divisions keep all their companies).", "",
                  "| at most N companies per division | divisions kept | companies in total |",
                  "|---|---|---|"]
        for cap in (100, 200, 300):
            bal = d.sample(frac=1, random_state=0).groupby("division").head(cap)
            keep = bal.division.value_counts()
            keep = keep[keep >= 50]
            lines.append(f"| {cap} | {len(keep)} | {keep.sum():,} |")
        lines.append("")

    keep_cols = ["company_key", "id", "name", "legal_name", "hr_objective", "website", "wz_label", "division",
                 "website_ok", "text_ok", "strict", "relaxed"]
    tr[tr.relaxed][keep_cols].to_parquet(out / "training_pool_relaxed.parquet", index=False)
    te[te.wz_label.notna()][keep_cols].to_parquet(out / "pfa_test_labelled.parquet", index=False)
    lines += ["Saved: training_pool_relaxed.parquet (relaxed set, column 'strict' marks the strict subset)",
              "and pfa_test_labelled.parquet (PfA companies with a WZ label). Training and test do not",
              "overlap: every company linked to the PfA register is in the test file only.", ""]
    return lines


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cleaned", default=str(RAW / "pfa_cleaned_geo.parquet"))
    ap.add_argument("--pfa-full", default=str(RAW / "geoextract" / "pfa_linked_full.parquet"))
    ap.add_argument("--ind-full", default=str(RAW / "geoextract" / "DE_is_industrial_full.parquet"))
    ap.add_argument("--out", default=str(REPO / "data" / "interim" / "nace_labels"))
    main(ap.parse_args())
