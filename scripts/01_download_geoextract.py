"""Step 01 - download the raw company data from the geoextract company database, via its API.

The geoextract database merges several public sources per company (MaStR, OpenStreetMap,
EU emissions register IED, commercial register, Wikidata, Overture, PfA waste heat register).
Access needs a password from the data provider (thesis supervision); address and password are read from the file .env in the
repository folder (never committed; see .env.example):
    COMPANIES_API_URL=https://...
    COMPANIES_API_PASSWORD=...

Used for the thesis (run from the repository folder):
    python scripts/01_download_geoextract.py extract      # DE, industrial, full tier (~121 MB)
    python scripts/01_download_geoextract.py pfa-subset   # companies linked to the PfA register
    -> data/raw/geoextract/DE_is_industrial_full.parquet
       data/raw/geoextract/pfa_linked_full.parquet  and  data/raw/geoextract/report.md

Other modes (exploration, not needed to rebuild the thesis data):
    explore     saves the API's own description of the data to data/raw/geoextract/api_explore/
    download    page-by-page download (resumes if interrupted)
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
RAW_GEO = REPO / "data" / "raw" / "geoextract"
PAUSE_SECONDS = 0.5      # wait between requests, to be gentle with the server
MAX_RETRIES = 5


BASE = None   # read from .env in make_session()


def make_session():
    global BASE
    load_dotenv(REPO / ".env")
    BASE = os.environ.get("COMPANIES_API_URL", "").rstrip("/")
    token = os.environ.get("COMPANIES_API_PASSWORD")
    if not BASE or not token:
        sys.exit("Address or password missing. Put COMPANIES_API_URL=... and COMPANIES_API_PASSWORD=... "
                 "in the .env file in the repository folder (see .env.example).")
    s = requests.Session()
    s.headers["Authorization"] = f"Bearer {token}"
    return s


def get(session, path, params=None, timeout=120):
    """GET with retries: waits longer after each failed try (5xx errors, timeouts)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = session.get(f"{BASE}{path}", params=params, timeout=timeout)
            if r.status_code == 401:
                sys.exit("401 Unauthorized: the password was not accepted.")
            if r.status_code < 500:
                r.raise_for_status()
                return r
            print(f"  server error {r.status_code}, try {attempt}/{MAX_RETRIES}")
        except requests.exceptions.RequestException as e:
            if isinstance(e, requests.exceptions.HTTPError):
                raise
            print(f"  connection problem ({e.__class__.__name__}), try {attempt}/{MAX_RETRIES}")
        time.sleep(5 * attempt)
    sys.exit(f"Giving up on {path} after {MAX_RETRIES} tries.")


def rows_from_json(data):
    """The response may be a list of rows, a dict holding such a list, or GeoJSON."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        if data.get("type") == "FeatureCollection":
            rows = []
            for f in data.get("features", []):
                row = dict(f.get("properties") or {})
                geom = f.get("geometry") or {}
                if geom.get("type") == "Point":
                    row["lon"], row["lat"] = geom["coordinates"][:2]
                rows.append(row)
            return rows
        for key in ("items", "data", "results", "companies", "rows", "records"):
            if isinstance(data.get(key), list):
                return data[key]
    raise ValueError(f"Unknown response shape: {str(data)[:300]}")


def to_frame(rows):
    """Turn rows into a table; nested values (lists/dicts) are stored as JSON text."""
    df = pd.DataFrame(rows)
    for col in df.columns:
        if df[col].map(lambda v: isinstance(v, (list, dict))).any():
            df[col] = df[col].map(lambda v: json.dumps(v, ensure_ascii=False)
                                  if isinstance(v, (list, dict)) else v)
    return df


def explore(session):
    out = RAW_GEO / "api_explore"
    out.mkdir(parents=True, exist_ok=True)
    for name in ("manifest", "summary", "extracts", "ui"):
        r = get(session, f"/v1/{name}")
        (out / f"{name}.json").write_text(json.dumps(r.json(), indent=2, ensure_ascii=False),
                                          encoding="utf-8")
        print(f"saved {name}.json")
        time.sleep(PAUSE_SECONDS)

    for label, params in (("all companies", {}), ("industrial only", {"industrial": "true"})):
        r = get(session, "/v1/companies", {**params, "count_only": "true"})
        print(f"count, {label}: {r.text[:200]}")
        time.sleep(PAUSE_SECONDS)

    r = get(session, "/v1/companies", {"limit": 20})
    data = r.json()
    (out / "sample_companies.json").write_text(json.dumps(data, indent=2, ensure_ascii=False),
                                               encoding="utf-8")
    rows = rows_from_json(data)
    print(f"\nsaved sample_companies.json ({len(rows)} rows). Columns:")
    cols = sorted({k for row in rows for k in row})
    for c in cols:
        print("  ", c)

    hits = [c for c in cols if any(w in c.lower() for w in
            ("nace", "wz", "sector", "branch", "industry", "web", "url", "desc", "purpose",
             "gegenstand", "employ", "register", "source"))]
    print("\nColumns that look relevant (NACE/WZ, website, description, size, register, source):")
    print("  ", hits or "none found by name - check manifest.json")
    print(f"\nDone: {out}")


def download(session, industrial, page_size, extra):
    out = RAW_GEO
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    params = dict(extra)
    if industrial:
        params["industrial"] = "true"

    r = get(session, "/v1/companies", {**params, "count_only": "true"})
    print(f"Server count for this selection: {r.text[:200]}")

    offset, page = 0, 0
    while True:
        part_file = parts / f"part_{page:05d}.parquet"
        if part_file.exists():                      # resume: skip saved pages
            n = len(pd.read_parquet(part_file))
        else:
            r = get(session, "/v1/companies", {**params, "limit": page_size, "offset": offset})
            rows = rows_from_json(r.json())
            n = len(rows)
            if n:
                to_frame(rows).to_parquet(part_file, index=False)
            time.sleep(PAUSE_SECONDS)
        print(f"page {page}: {n} rows (offset {offset})")
        if n < page_size:
            break
        offset += page_size
        page += 1

    files = sorted(parts.glob("part_*.parquet"))
    if not files:
        sys.exit("No rows downloaded.")
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    final = out / ("geoextract_industrial.parquet" if industrial else "geoextract_companies.parquet")
    df.to_parquet(final, index=False)
    size_mb = final.stat().st_size / 1e6
    print(f"\nSaved {final}: {len(df):,} rows, {df.shape[1]} columns, {size_mb:.1f} MB")
    print("Compare the row count with the server count printed at the start.")


def extract(session, area, sector, tier):
    """Download one ready-made file listed by /v1/extracts, check its checksum."""
    import hashlib
    items = get(session, "/v1/extracts").json()
    match = [e for e in items if e["area"] == area and e["sector"] == sector and e["tier"] == tier]
    if not match:
        sys.exit(f"No extract for area={area}, sector={sector}, tier={tier}. See api_explore/extracts.json")
    e = match[0]
    out = RAW_GEO / f"{area}_{sector}_{tier}.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_size == e["bytes"]:
        print(f"{out} already complete")
    else:
        print(f"Downloading {e['url']} ({e['bytes'] / 1e6:.0f} MB)")
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                with session.get(e["url"], stream=True, timeout=300) as r:
                    r.raise_for_status()
                    done = 0
                    with open(out, "wb") as f:
                        for chunk in r.iter_content(chunk_size=1 << 20):
                            f.write(chunk)
                            done += len(chunk)
                            print(f"\r  {done / 1e6:.0f} / {e['bytes'] / 1e6:.0f} MB", end="")
                print()
                break
            except requests.exceptions.RequestException as err:
                print(f"\n  problem ({err.__class__.__name__}), try {attempt}/{MAX_RETRIES}")
                time.sleep(10 * attempt)
        else:
            sys.exit("Download failed.")
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    if h.hexdigest() != e["sha256"]:
        sys.exit(f"Checksum does not match: {out} is damaged. Delete it and run again.")
    print(f"OK: {out} is complete and undamaged.")


def pfa_subset(path):
    """Keep only companies linked to the PfA register and report how full each column is."""
    df = pd.read_parquet(path)
    is_pfa = df["source"].fillna("").str.contains("abwaerme")
    pfa = df[is_pfa].copy()
    print(f"{path}: {len(df):,} companies, of which {len(pfa):,} linked to PfA (expected about 5,928)")

    key_cols = ["nace_primary", "nace_codes", "nace_section", "wz_code", "nace_method",
                "nace_confidence", "hr_objective", "website", "legal_name", "hr_id",
                "imp_register_no", "wd_industry", "grounds_area_m2", "business_type"]
    key_cols = [c for c in key_cols if c in df.columns]
    lines = ["# Report on the geoextract data", "",
             f"File: {path}", f"All companies: {len(df):,}", f"Linked to PfA: {len(pfa):,}", "",
             "## Share of rows with a value", "",
             "| column | all companies | PfA-linked |", "|---|---|---|"]
    for c in key_cols:
        lines.append(f"| {c} | {df[c].notna().mean():.1%} | {pfa[c].notna().mean():.1%} |")

    for c in ("nace_method", "nace_section", "source", "business_type"):
        if c in df.columns:
            lines += ["", f"## Values of {c} (PfA-linked, top 20)", "", "```",
                      pfa[c].value_counts(dropna=False).head(20).to_string(), "```"]

    if "nace_reasoning" in df.columns:
        ex = df[df["nace_primary"].notna()][["name", "nace_primary", "nace_method",
                                             "nace_confidence", "nace_reasoning"]].head(10)
        lines += ["", "## Examples of rows with a NACE code (any company)", "", "```",
                  ex.to_string(max_colwidth=120), "```"]

    for c in ("mastr", "ied", "abwaerme", "register", "wikidata"):
        if c in df.columns:
            v = pfa[c].dropna()
            first = v.iloc[0] if len(v) else None
            if isinstance(first, str):
                try:
                    first = json.loads(first)
                except ValueError:
                    pass
            if hasattr(first, "tolist"):
                first = first.tolist()
            sample = first[0] if isinstance(first, list) and first else first
            keys = sorted(sample.keys()) if isinstance(sample, dict) else type(sample).__name__
            lines += ["", f"## Nested source '{c}': {len(v):,} PfA-linked rows have it", "",
                      f"fields: {keys}"]

    out = RAW_GEO / "pfa_linked_full.parquet"
    pfa.to_parquet(out, index=False)
    (RAW_GEO / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved {out} ({out.stat().st_size / 1e6:.1f} MB) and {RAW_GEO / 'report.md'}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["explore", "download", "extract", "pfa-subset"])
    ap.add_argument("--area", default="DE", help="extract: area, e.g. DE or bayern")
    ap.add_argument("--sector", default="is_industrial", help="extract: e.g. is_industrial, all")
    ap.add_argument("--file", default=str(RAW_GEO / "DE_is_industrial_full.parquet"),
                    help="pfa-subset: the downloaded extract")
    ap.add_argument("--industrial", action="store_true", help="only companies flagged as industrial")
    ap.add_argument("--page-size", type=int, default=2000, help="rows per request (default 2000)")
    ap.add_argument("--tier", default=None, help="value for the API's 'tier' option (see manifest.json)")
    ap.add_argument("--state", default=None, help="only one federal state")
    args = ap.parse_args()

    if args.mode == "pfa-subset":
        pfa_subset(args.file)
        sys.exit(0)
    session = make_session()
    if args.mode == "explore":
        explore(session)
    elif args.mode == "extract":
        extract(session, args.area, args.sector, args.tier or "full")
    else:
        extra = {k: v for k, v in (("tier", args.tier), ("state", args.state)) if v}
        download(session, args.industrial, args.page_size, extra)