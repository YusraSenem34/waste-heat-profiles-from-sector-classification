"""
Find websites that were probably scraped in the wrong language because of the visitor's location
(e.g. scraping from Turkey: big sites redirect to /tr/tr/), or that ended up in English.
Step 03b (only if needed). Writes a list you can scrape again with
    python scripts/03_scrape_websites.py --contact ... --only-sites data/interim/scraping/sites_to_rescrape.txt

Run from the repository folder:  python scripts/03b_find_relocated.py
"""
import argparse, json, re
from collections import Counter
from urllib.parse import urlparse
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "data" / "interim" / "nace_labels"
SCRAPE = REPO / "data" / "interim" / "scraping"
INPUTS = [str(LABELS / "training_pool_relaxed.parquet"), str(LABELS / "pfa_test_labelled.parquet")]

LOCALE = re.compile(r"^/([a-z]{2})(?:[-_]([a-z]{2}))?(?:/([a-z]{2})(?:[-_]([a-z]{2}))?)?(?=/|$)", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default=str(SCRAPE / "pages.jsonl"))
    ap.add_argument("--out", default=str(SCRAPE / "sites_to_rescrape.txt"))
    a = ap.parse_args()

    blocks, prev = {}, None                      # last scrape block per site
    for line in open(a.pages, encoding="utf-8"):
        r = json.loads(line)
        if r["website"] != prev:
            blocks[r["website"]] = []
            prev = r["website"]
        blocks[r["website"]].append(r)

    reasons, chosen = Counter(), []
    for site, recs in blocks.items():
        homes = [r for r in recs if r.get("page_type") in ("home", "home_en_replaced") and not r.get("error")]
        if not homes:
            continue
        final_home = homes[-1]                   # the home page that was finally used
        why = None
        m = LOCALE.match(urlparse(final_home.get("final_url") or "").path)
        codes = {c.lower() for c in (m.groups() if m else ()) if c}
        if codes and "de" not in codes:
            why = "home_in_foreign_country_version"          # e.g. /tr/tr/, /en-tr/
        elif any(r.get("lang") == "tr" for r in recs if not r.get("error")):
            why = "turkish_pages"
        elif sum(r.get("lang") not in ("de", "en", None) for r in recs if not r.get("error")) * 2 >= \
                max(1, sum(not r.get("error") for r in recs)):
            why = "many_foreign_country_pages"                 # e.g. links to /jp/, /be/nl, /cz/cs
        elif final_home.get("lang") not in ("de", None):
            why = f"home_language_{final_home.get('lang')}"   # English or other
        if why:
            reasons[why] += 1
            chosen.append(site)

    with open(a.out, "w", encoding="utf-8") as f:
        f.write("\n".join(chosen) + "\n")
    print(f"{len(chosen)} sites written to {a.out}")
    for k, v in reasons.most_common():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
