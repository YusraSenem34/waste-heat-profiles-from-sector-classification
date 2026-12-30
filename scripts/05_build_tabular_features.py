"""
Step 05 - extra (non-text) company features from the geoextract file, for notebook 05 (AutoGluon).
One row per company id; notebook 05 joins them to the training pool / PfA test set on the column "id".

Run from the repository folder:
    python scripts/05_build_tabular_features.py
Input:  data/raw/geoextract/DE_is_industrial_full.parquet (step 01)
Output: data/processed/tabular_features.parquet

Features kept (all describe the company, none is derived from its WZ code):
  location      state, latitude, longitude
  company       legal_form, register_type (HRA/HRB/GnR/...), founded_year, hr_capital, hr_status
  site          grounds_area_m2
  web           website_kind (own / chain / directory / ...)
  sources       has_osm, has_ied, has_overture, has_register, has_wikidata, n_sources
  OpenStreetMap osm_tag (e.g. "industrial=factory", "shop=bakery")
  EU emissions  ied_activity (IED Annex I activity code, e.g. "2.6")
  Overture      overture_category (top-level place category)
  MaStR plants  mastr_n_sites, mastr_units, mastr_main_tech, mastr_kw_total,
                mastr_kw_<tech> (solar, wind, combustion, biomass, hydro, storage, other),
                mastr_first_year, mastr_last_year

Columns deliberately LEFT OUT (would leak the answer or mark the test set):
  business_type / business_subtype  derived from the MaStR WZ section for 99.9 % of companies
                                    ("power" -> 99.7 % division 35): this IS the label
  mastr_wz_*, nace_*, wz_code       the WZ / NACE code itself
  abwaerme, source, source_count    "abwaerme" = company is in the PfA waste heat data, i.e. exactly
                                    the test set; a model would learn "test company" instead of sector
  ids, phone, VAT, register numbers identifiers, no meaning for the sector
  confidence_score, merged_at, ...  metadata of the merging pipeline
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
TECHS = ["solar", "wind", "combustion", "biomass", "hydro", "storage"]
OSM_KEYS = ["industrial", "craft", "shop", "amenity", "office", "man_made", "power",
            "generator:source", "healthcare", "tourism", "leisure", "landuse", "building"]


def first(lst, key):
    if lst is None or len(lst) == 0:
        return None
    return lst[0].get(key)


def osm_tag(lst):
    if lst is None or len(lst) == 0:
        return None
    for e in lst:
        try:
            tags = json.loads(e.get("osm_tags") or "{}")
        except (TypeError, ValueError):
            continue
        for k in OSM_KEYS:
            if k in tags and tags[k] not in ("yes", None):
                return f"{k}={tags[k]}"
    return None


def year(s):
    try:
        return int(str(s)[:4])
    except (TypeError, ValueError):
        return np.nan


def mastr_features(lst):
    out = {"mastr_n_sites": 0, "mastr_units": 0, "mastr_kw_total": 0.0,
           **{f"mastr_kw_{t}": 0.0 for t in TECHS + ["other"]}}
    years = []
    if lst is not None:
        for e in lst:
            out["mastr_n_sites"] += 1
            out["mastr_units"] += int(e.get("mastr_units") or 0)
            years.append(year(e.get("mastr_commissioned")))
            try:
                detail = json.loads(e.get("mastr_tech_detail") or "{}")
            except (TypeError, ValueError):
                detail = {}
            for tech, units in detail.items():
                kw = sum(float(u.get("Bruttoleistung") or 0) for u in units)
                out[f"mastr_kw_{tech if tech in TECHS else 'other'}"] += kw
                out["mastr_kw_total"] += kw
    kws = {t: out[f"mastr_kw_{t}"] for t in TECHS + ["other"]}
    out["mastr_main_tech"] = max(kws, key=kws.get) if out["mastr_kw_total"] > 0 else None
    years = [y for y in years if not np.isnan(y)]
    out["mastr_first_year"] = min(years) if years else np.nan
    out["mastr_last_year"] = max(years) if years else np.nan
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ind-full", default=str(REPO / "data" / "raw" / "geoextract" / "DE_is_industrial_full.parquet"))
    ap.add_argument("--ids-from", nargs="*", default=None,
                    help="optional parquet files with an 'id' column (e.g. training pool and test set): "
                         "only these companies are processed (faster)")
    ap.add_argument("--out", default=str(REPO / "data" / "processed" / "tabular_features.parquet"))
    a = ap.parse_args()

    cols = ["id", "state", "latitude", "longitude", "legal_form", "hr_capital", "hr_status",
            "grounds_area_m2", "website_kind", "osm", "ied", "overture", "register", "wikidata", "mastr"]
    t = pq.read_table(a.ind_full, columns=cols).to_pandas()
    if a.ids_from:
        ids = set().union(*(set(pd.read_parquet(f, columns=["id"])["id"]) for f in a.ids_from))
        t = t[t["id"].isin(ids)].reset_index(drop=True)
    print("companies:", len(t))

    f = t[["id", "state", "latitude", "longitude", "legal_form", "hr_capital", "hr_status",
           "grounds_area_m2", "website_kind"]].copy()
    for src in ("osm", "ied", "overture", "register", "wikidata"):
        f[f"has_{src}"] = t[src].map(lambda l: l is not None and len(l) > 0)
    f["n_sources"] = f[[c for c in f.columns if c.startswith("has_")]].sum(axis=1) + 1   # + MaStR
    f["osm_tag"] = t["osm"].map(osm_tag)
    f["ied_activity"] = t["ied"].map(lambda l: first(l, "ied_activity"))
    f["overture_category"] = t["overture"].map(lambda l: first(l, "ovt_root"))
    f["register_type"] = t["register"].map(lambda l: first(l, "register_type"))
    f["founded_year"] = t["register"].map(lambda l: year(first(l, "founded")))
    f = pd.concat([f, pd.DataFrame(list(t["mastr"].map(mastr_features)))], axis=1)

    f.to_parquet(a.out, index=False)
    print("written", a.out, f.shape)
    print((f.notna().mean().round(3) * 100).rename("% filled").to_string())


if __name__ == "__main__":
    main()
