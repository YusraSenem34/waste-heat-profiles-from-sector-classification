"""
Step 04 - turn pages.jsonl (from step 03) into clean website texts per company
and add them as NEW columns to the training / test files. The business purpose
column (hr_objective) is left untouched.

Cleaning steps (per website):
  1. keep pages without error and with text
  2. remove lines that repeat on many pages of the same site (menus, slogans, footers)
  3. remove links, e-mail addresses, phone numbers, cookie / privacy / imprint sentences
  4. join pages in order: home -> about -> products -> other
  5. language of the whole text = language of most words (German / English / other)

New columns:
  web_text           full cleaned text, all pages (case and punctuation kept -> BERT / LLM)
  web_text_home      home page only
  web_text_selected  home + about + products pages ("Selected Links" idea, Beuter et al. 2025)
  web_text_lower     web_text in lower case (for TF-IDF)
  web_lang           de / en / other / none
  web_share_de       share of words on German pages
  web_n_words, web_n_pages, web_pages (list of URLs used), web_scraped_at
  web_ok             True if web_n_words >= MIN_WORDS (50 words, Jani 2025, p.30)
  web_site_shared    number of companies using the same website (> 1: same text for several companies)
  web_name_match     a distinctive word of the company name appears in the text (False -> check by hand)
Pages in languages other than German / English are left out; a site whose text is MOSTLY in another
language is dropped completely (usually an expired domain showing unrelated content).

Run from the repository folder (defaults: pages = data/interim/scraping/pages.jsonl,
input = the two files from step 02, output = data/processed/):
  python scripts/04_build_web_text.py
Writes data/processed/training_pool_relaxed_web.parquet, pfa_test_labelled_web.parquet, web_text_summary.md
"""
import argparse, json, os, re
from collections import Counter

import pandas as pd
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "data" / "interim" / "nace_labels"
SCRAPE = REPO / "data" / "interim" / "scraping"
INPUTS = [str(LABELS / "training_pool_relaxed.parquet"), str(LABELS / "pfa_test_labelled.parquet")]
PROCESSED = REPO / "data" / "processed"

MIN_WORDS = 50
REPEAT_SHARE = 0.5          # a line on >= 50% of a site's pages (and >= 3 pages) counts as boilerplate
ORDER = {"home": 0, "about": 1, "products": 2, "other": 3}

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
MAIL_RE = re.compile(r"\S+@\S+\.\w+")
PHONE_RE = re.compile(r"(\+?\d[\d\s/().-]{6,}\d)")
NOISE_RE = re.compile(r"(cookie|datenschutz|privacy|impressum|imprint|alle rechte vorbehalten|all rights reserved|"
                      r"javascript|newsletter abonnieren)", re.I)


def clean_lines(text):
    out = []
    for line in text.splitlines():
        line = URL_RE.sub(" ", line)
        line = MAIL_RE.sub(" ", line)
        line = PHONE_RE.sub(" ", line)
        line = re.sub(r"\s+", " ", line).strip()
        if len(line) < 3 or NOISE_RE.search(line):
            continue
        out.append(line)
    return out


KEEP_LANG = {None, "de", "en"}


# placeholder text from website templates ("lorem ipsum ...") is not about the company
LOREM = set("""lorem ipsum dolor sit amet consectetur adipiscing elit sed eiusmod tempor incididunt labore dolore
magna aliqua enim minim veniam quis nostrud exercitation ullamco laboris nisi aliquip commodo consequat duis aute
irure reprehenderit voluptate velit esse cillum fugiat nulla pariatur excepteur sint occaecat cupidatat proident
sunt culpa officia deserunt mollit anim laborum voluptatem quia dolorum nostrum aut maiores ipsa rerum
expedita blanditiis optio possimus aperiam reiciendis laudantium perferendis impedit dicta eius fuga sapiente
temporibus accusamus nesciunt odit maxime eligendi omnis massa aliquam hendrerit urna pellentesque sapien
fringilla mattis ligula ultrices mauris maecenas vitae tellus""".split())
# frequent short words, to rescue pages that langdetect gets wrong (tables, product lists, addresses)
DE_WORDS = set("der die das und mit für von zu ist sind wir unsere unser ein eine einen auf im den dem des "
               "nicht auch bei oder als werden wird sie ihr ihre aus nach über".split())
EN_WORDS = set("the and of to for with is are we our your this that from".split())


def share(text, vocab):
    w = re.findall(r"[a-zäöüß]+", text.lower())
    return sum(t in vocab for t in w) / len(w) if w else 0.0


def build_site(pages):
    pages = [p for p in pages if not p.get("error") and p.get("text") and p["page_type"] in ORDER]
    # 1. leave out placeholder ("lorem ipsum") pages
    pages = [p for p in pages if share(p["text"], LOREM) < 0.2]
    # 2. correct the language of pages that langdetect got wrong: German / English filler words decide
    for p in pages:
        if p.get("lang") not in KEEP_LANG and p.get("n_words", 0) >= 30:
            de, en = share(p["text"], DE_WORDS), share(p["text"], EN_WORDS)
            if max(de, en) >= 0.05:
                p = p.update({"lang": "de" if de >= en else "en", "lang_fixed": True}) or p
    # 3. a site where MOST pages are in another language is usually an expired domain showing unrelated
    #    content (seen in testing: a wind farm domain showing foreign advertising) -> drop the site.
    #    Counted by pages, not words: one long misdetected table must not decide for the whole site.
    if pages and sum(p.get("lang") in KEEP_LANG for p in pages) / len(pages) < 0.5:
        return {"dropped": "mostly_other_language"}
    pages = [p for p in pages if p.get("lang") in KEEP_LANG]
    if not pages:
        return None
    pages.sort(key=lambda p: (ORDER[p["page_type"]], p["url"]))
    per_page = [clean_lines(p["text"]) for p in pages]
    # boilerplate: lines repeated on many pages of the same site
    if len(pages) >= 3:
        cnt = Counter(l for lines in per_page for l in set(lines))
        rep = {l for l, c in cnt.items() if c >= max(3, REPEAT_SHARE * len(pages))}
        per_page = [[l for l in lines if l not in rep] for lines in per_page]
    # drop exact duplicate lines across the site (keep first)
    seen, texts = set(), []
    for lines in per_page:
        keep = []
        for l in lines:
            if l not in seen:
                seen.add(l); keep.append(l)
        texts.append("\n".join(keep))

    words = lambda t: len(t.split())
    lang_words = Counter()
    for p, t in zip(pages, texts):
        lang_words[p.get("lang") or "none"] += words(t)
    total = sum(lang_words.values())
    main_lang = lang_words.most_common(1)[0][0] if total else "none"
    full = "\n\n".join(t for t in texts if t)
    sel = "\n\n".join(t for p, t in zip(pages, texts) if t and p["page_type"] in ("home", "about", "products"))
    home = "\n\n".join(t for p, t in zip(pages, texts) if t and p["page_type"] == "home")
    return {
        "web_text": full,
        "web_text_home": home,
        "web_text_selected": sel,
        "web_text_lower": full.lower(),
        "web_lang": main_lang if main_lang in ("de", "en", "none") else "other",
        "web_share_de": round(lang_words["de"] / total, 3) if total else 0.0,
        "web_n_words": words(full),
        "web_n_pages": sum(1 for t in texts if t),
        "web_pages": [p["url"] for p, t in zip(pages, texts) if t],
        "web_scraped_at": max(p.get("fetched_at") or "" for p in pages),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", default=str(SCRAPE / "pages.jsonl"))
    ap.add_argument("--input", nargs="+", default=INPUTS)
    ap.add_argument("--out", default=str(PROCESSED))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # The scraper writes all pages of one site together (one block). If a site was scraped again
    # (--retry-errors, --only-sites), the LAST block with a working home page is used.
    blocks = {}
    with open(a.pages, encoding="utf-8") as f:
        prev = None
        for line in f:
            r = json.loads(line)
            if r["website"] != prev:
                blocks.setdefault(r["website"], []).append([])
                prev = r["website"]
            blocks[r["website"]][-1].append(r)
    by_site, errors = {}, Counter()
    for site, bl in blocks.items():
        good = [b for b in bl if any(not x.get("error") and x.get("page_type") in ("home", "home_en_replaced") for x in b)]
        by_site[site] = (good or bl)[-1]
    # home page errors: only sites whose home page NEVER worked (a retry may have fixed earlier errors);
    # the error of the latest attempt is counted
    for site, recs in by_site.items():
        homes = [r for r in recs if r.get("page_type") in ("home", "home_en_replaced")]
        if homes and all(r.get("error") for r in homes):
            errors[homes[-1]["error"].split(" ")[0]] += 1
    sites = {s: build_site(p) for s, p in by_site.items()}
    dropped = [s for s, v in sites.items() if v and "dropped" in v]
    sites = {s: (None if (v and "dropped" in v) else v) for s, v in sites.items()}
    print(f"sites in pages.jsonl: {len(sites)} | with usable text: {sum(v is not None for v in sites.values())}"
          f" | dropped (mostly another language): {len(dropped)}")

    lines = ["# Website text summary", "", f"Sites scraped: {len(sites)}", "",
             f"Sites whose home page could not be downloaded: {sum(errors.values())} "
             f"({sum(errors.values()) / max(len(by_site), 1):.1%})",
             "Reasons: " + ", ".join(f"{k} {v}" for k, v in errors.most_common()), "",
             f"Dropped because most of the text is in another language (likely expired domain): {len(dropped)} "
             + (", ".join(dropped[:20])), ""]
    for path in a.input:
        d = pd.read_parquet(path)
        site_df = pd.DataFrame([{"website": s, **v} for s, v in sites.items() if v is not None])
        d = d.merge(site_df, on="website", how="left")
        d["web_n_words"] = d["web_n_words"].fillna(0).astype(int)
        d["web_ok"] = d["web_n_words"] >= MIN_WORDS
        # how many companies in this file share the same website (same text, maybe different labels!)
        d["web_site_shared"] = d.groupby("website")["website"].transform("size").where(d["web_ok"], 0)
        # does a distinctive word of the company name appear in the website text? (quick plausibility flag)
        LEGAL = {"gmbh", "co", "kg", "ag", "eg", "ev", "e", "v", "mbh", "ug", "gbr", "ohg", "se", "und", "der",
                 "die", "das", "für", "fuer", "von", "betr", "betriebs", "verwaltungs", "beteiligungs", "holding"}
        def name_match(row):
            if not row["web_ok"] or not isinstance(row.get("name"), str):
                return None
            toks = [t for t in re.split(r"[^a-zäöüß0-9]+", row["name"].lower()) if len(t) >= 4 and t not in LEGAL]
            text = row["web_text_lower"] or ""
            return any(t in text for t in toks) if toks else None
        d["web_name_match"] = d.apply(name_match, axis=1)
        name = os.path.splitext(os.path.basename(path))[0] + "_web"
        d.to_parquet(os.path.join(a.out, name + ".parquet"), index=False)
        tried = d["website"].isin(sites.keys())
        lines += [f"## {name}", "",
                  f"- companies: {len(d)}; website scraped: {int(tried.sum())}",
                  f"- usable text (>= {MIN_WORDS} words): {int(d['web_ok'].sum())} "
                  f"({d['web_ok'].mean():.1%} of all companies)",
                  f"- language of usable texts: " +
                  ", ".join(f"{k} {v}" for k, v in d.loc[d.web_ok, 'web_lang'].value_counts().items()),
                  f"- words per usable text: median {d.loc[d.web_ok, 'web_n_words'].median():.0f}, "
                  f"25% {d.loc[d.web_ok, 'web_n_words'].quantile(.25):.0f}, "
                  f"75% {d.loc[d.web_ok, 'web_n_words'].quantile(.75):.0f}",
                  f"- usable texts on a website shared by several companies: {int((d.web_site_shared > 1).sum())} "
                  f"(split train/test by website, not only by company!)",
                  f"- company name not found in website text: {int((d.web_name_match == False).sum())} (check by hand)",
                  f"- with both website text and business purpose: "
                  f"{int((d.web_ok & d['hr_objective'].notna()).sum()) if 'hr_objective' in d else 'n/a'}", ""]
        print("written", name)
    open(os.path.join(a.out, "web_text_summary.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
