"""
Step 03 - scrape company websites for NACE / WZ 2025 prediction (master's thesis, part 1).

What it does, per company website:
  1. Reads robots.txt and skips pages the site does not allow.
  2. Downloads the home page (asks for the German version: Accept-Language: de).
     If the home page is English and the site links a German version (hreflang="de"),
     the German version is used instead.
  3. Picks up to MAX_SUBPAGES subpages on the same site, in this order:
       about / company pages  ->  products / services pages  ->  other pages
     and skips imprint, contact, privacy, jobs, news, shop and download pages.
     (Keyword list based on the "Selected Links" list of Statistics Austria,
      Beuter et al. 2025, p.186, plus the pages to skip.)
  4. Extracts the main text of every page with trafilatura (menus, footers removed).
  5. Detects the language of every page (fixed seed, so results are repeatable).
  6. Writes ONE LINE PER PAGE to pages.jsonl. Nothing is merged or shortened here;
     04_build_web_text.py does that, so you can test "home only / selected pages / all pages".

Polite and safe:
  - one site is scraped by one worker, with DELAY seconds between its pages
  - different sites run in parallel (WORKERS)
  - clear user agent with your contact address
  - resumable: sites already in done_sites.txt are skipped when you restart

Run from the repository folder (laptop or cluster, no GPU needed). Defaults: input = the two files
from step 02 (data/interim/nace_labels/), output = data/interim/scraping/.
  python scripts/03_scrape_websites.py --contact "your.email@bht-berlin.de"
  Test first with a few sites:   add  --limit 20
  Again for sites that failed:   add  --retry-errors
  Again for listed sites:        add  --only-sites data/interim/scraping/sites_to_rescrape.txt  (step 03b)
Note: scrape from Germany - some large sites redirect visitors from abroad to another language.
"""
import argparse, json, os, re, threading, time, urllib.robotparser
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from urllib.parse import urljoin, urlparse, urldefrag, unquote

import pandas as pd
import requests
import trafilatura
from bs4 import BeautifulSoup
from langdetect import DetectorFactory, detect_langs
from pathlib import Path
REPO = Path(__file__).resolve().parents[1]
LABELS = REPO / "data" / "interim" / "nace_labels"
SCRAPE = REPO / "data" / "interim" / "scraping"
INPUTS = [str(LABELS / "training_pool_relaxed.parquet"), str(LABELS / "pfa_test_labelled.parquet")]

DetectorFactory.seed = 0          # langdetect gives different answers without a fixed seed (Jani 2025, p.28)

# ---------------------------------------------------------------- page selection rules
# A link is split into word pieces (tokens). "prefix" lists match the start of a token,
# "token" lists must match a whole token (so "press" does not hit "pressen", "search" not "research").
ABOUT = ["ueber", "uber", "über", "about", "unternehmen", "company", "firma", "profil", "portrait",
         "portraet", "geschichte", "histor", "organisation", "willkommen", "welcome", "philosophie",
         "enterprise"]
PRODUCTS = ["produkt", "product", "leistung", "dienstleistung", "service", "angebot", "offer", "loesung",
            "lösung", "solution", "sortiment", "kompetenz", "technolog", "fertigung", "herstellung",
            "manufactur", "manufaktur", "verfahren", "anwendung", "application", "artikel", "article"]
SKIP_PREFIX = ["impressum", "imprint", "kontakt", "contact", "datenschutz", "privacy", "cookie", "disclaimer",
               "karriere", "career", "stellenangebot", "stellenausschreibung", "bewerb", "newsletter",
               "barrierefrei", "accessibility", "sitemap", "warenkorb", "checkout", "login", "anmeld",
               "download", "widerruf", "anfahrt", "wegbeschreibung", "galerie", "gallery", "veranstaltung",
               "pressemitteil", "facebook", "twitter", "instagram", "linkedin", "xing", "whatsapp", "youtube"]
SKIP_TOKEN = {"agb", "terms", "legal", "jobs", "job", "news", "presse", "press", "blog", "aktuelles",
              "termine", "events", "shop", "cart", "suche", "search", "tag", "category", "feed", "share",
              "bilder", "register", "ausbildung"}
SKIP_SUBSTR = ["mailto:", "tel:", "javascript:", "wp-json", "cdn-cgi", "email-protection", "pdf=", "print=",
               "finden-sie-uns"]
# links to another language version of the site (e.g. /en/, ?lang=fr); German is kept
LANG_SWITCH = re.compile(r"(^/(en|fr|it|es|nl|pl|cs|da|ru|tr|zh|ja|pt|sv|hu|ro|fi|no|sk|sl|hr|bg|el|ko|ar|uk)"
                         r"([-_][a-z]{2})?(/|$))|((lang|language|locale|l)=(?!de)[a-z]{2})", re.I)
# country / language part at the start of a path: /de/, /tr/tr/, /de-at/, /tr_tr/, /en-gb/ ...
LOCALE_PREFIX = re.compile(r"^/[a-z]{2}([-_][a-z]{2})?(/[a-z]{2}([-_][a-z]{2})?)?(?=/|$)", re.I)
HOME_ALIASES = {"", "/index.html", "/index.htm", "/index.php", "/home", "/startseite", "/start", "/de"}
SKIP_EXT = re.compile(r"\.(pdf|jpe?g|png|gif|svg|webp|zip|rar|docx?|xlsx?|pptx?|mp4|mp3|avi|xml|json|css|js|ico)(\?|$)", re.I)

TIMEOUT = 15
MAX_BYTES = 3_000_000


def norm_host(url):
    h = (urlparse(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def url_key(url):
    """Same page = same key, whatever http/https, www or trailing '/'."""
    p = urlparse(url)
    return norm_host(url) + unquote(p.path).rstrip("/").lower() + ("?" + p.query if p.query else "")


def page_type(path_query, anchor):
    s = (unquote(path_query) + " " + (anchor or "")).lower()
    if any(k in s for k in SKIP_SUBSTR):
        return None
    tokens = [t for t in re.split(r"[^a-zäöüß]+", s) if t]
    has = lambda words: any(t.startswith(w) for t in tokens for w in words)
    if has(SKIP_PREFIX) or any(t in SKIP_TOKEN for t in tokens):
        return None
    if has(ABOUT):
        return "about"
    if has(PRODUCTS):
        return "products"
    return "other"


PRIORITY = {"home": 0, "about": 1, "products": 2, "other": 3}


def detect_language(text):
    if not text or len(text.split()) < 5:
        return None, 0.0
    try:
        best = detect_langs(text[:5000])[0]
        return best.lang, round(best.prob, 3)
    except Exception:
        return None, 0.0


class SiteScraper:
    def __init__(self, ua, delay, max_sub):
        self.ua, self.delay, self.max_sub = ua, delay, max_sub

    def _get(self, session, url):
        r = session.get(url, timeout=TIMEOUT, allow_redirects=True, stream=True)
        ctype = r.headers.get("Content-Type", "")
        if "html" not in ctype.lower():
            r.close()
            return r, None, f"not_html ({ctype[:40]})"
        content = r.raw.read(MAX_BYTES, decode_content=True)
        r.close()
        # requests assumes ISO-8859-1 when the server sends no charset; German umlauts then break.
        # Use the declared charset only if the server really sent one, else try UTF-8, then guess.
        if "charset=" in ctype.lower():
            html = content.decode(r.encoding or "utf-8", errors="replace")
        else:
            try:
                html = content.decode("utf-8")
            except UnicodeDecodeError:
                m = re.search(rb'charset=["\']?([\w-]+)', content[:3000], re.I)
                enc = m.group(1).decode() if m else (r.apparent_encoding or "cp1252")
                html = content.decode(enc, errors="replace")
        return r, html, None

    def scrape(self, website):
        """Return list of page records for one website."""
        session = requests.Session()
        session.headers.update({"User-Agent": self.ua, "Accept-Language": "de-DE,de;q=0.9,en;q=0.5"})
        full = website if website.startswith("http") else "https://" + website
        # always start at the domain root: some entries point to a subpage such as /Impressum
        start = f"{urlparse(full).scheme}://{urlparse(full).netloc}/"
        now = lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
        recs = []

        # robots.txt
        rp = urllib.robotparser.RobotFileParser()
        robots_url = f"{urlparse(start).scheme}://{urlparse(start).netloc}/robots.txt"
        try:
            rr = session.get(robots_url, timeout=TIMEOUT)
            rp.parse(rr.text.splitlines() if rr.status_code == 200 else [])
        except Exception:
            rp.parse([])
        allowed = lambda u: rp.can_fetch(self.ua, u)

        site_host = None          # set after the home page; subpages must stay on this site
        fetched_keys = set()      # final addresses already downloaded (after redirects)

        def fetch(url, ptype, anchor=""):
            rec = {"website": website, "url": url, "page_type": ptype, "priority": PRIORITY[ptype],
                   "anchor": (anchor or "")[:120], "fetched_at": now(), "status": None, "final_url": None,
                   "lang": None, "lang_prob": 0.0, "n_words": 0, "text": "", "error": None}
            if not allowed(url):
                rec["error"] = "robots_disallowed"
                return rec, None
            try:
                for attempt in (1, 2):          # one retry after a short pause (servers often reset connections)
                    try:
                        r, html, err = self._get(session, url)
                        break
                    except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
                        if attempt == 2:
                            raise
                        time.sleep(3)
                rec["status"], rec["final_url"] = r.status_code, r.url
                if err:
                    rec["error"] = err
                    return rec, None
                if r.status_code >= 400:
                    rec["error"] = f"http_{r.status_code}"
                    return rec, None
                if site_host and norm_host(r.url) != site_host:
                    # accept an alias domain only if the page path stays the same
                    # (e.g. dickkuechen.de/x -> dick-kuechen.de/x); share buttons etc. change the path
                    same_path = urlparse(r.url).path.rstrip("/") == urlparse(url).path.rstrip("/")
                    if not same_path:
                        rec["error"] = "offsite_redirect"
                        return rec, None
                fkey = url_key(r.url)
                if ptype != "home" and fkey in fetched_keys:
                    rec["error"] = "duplicate_page"     # another link already led to this page
                    return rec, None
                fetched_keys.add(fkey)
            except requests.exceptions.SSLError:
                rec["error"] = "ssl_error"; return rec, None
            except requests.exceptions.Timeout:
                rec["error"] = "timeout"; return rec, None
            except Exception as e:
                rec["error"] = type(e).__name__; return rec, None
            text = trafilatura.extract(html, include_comments=False, include_tables=True,
                                       favor_recall=True) or ""
            if not text:   # fallback: visible text
                soup = BeautifulSoup(html, "html.parser")
                for t in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                    t.decompose()
                text = soup.get_text(" ", strip=True)
            rec["text"] = text
            rec["n_words"] = len(text.split())
            rec["lang"], rec["lang_prob"] = detect_language(text)
            return rec, html

        # 1. home page
        home, html = fetch(start, "home")
        recs.append(home)
        if html is None:
            return recs
        base = home["final_url"] or start
        soup = BeautifulSoup(html, "html.parser")

        # 1b. Home page not German (e.g. English, or a country version chosen from the visitor's location,
        #     such as /tr/tr when scraping from Turkey) -> look for the German version:
        #     first the site's own hreflang="de" link, then common German locale addresses.
        if home["lang"] != "de":
            cands = []
            for alt in soup.find_all("link", rel="alternate", hreflang=re.compile(r"^de(-de)?$", re.I)):
                if alt.get("href"):
                    cands.append(urljoin(base, alt["href"]))
            root = f"{urlparse(base).scheme}://{urlparse(base).netloc}"
            if LOCALE_PREFIX.match(urlparse(base).path):
                cands += [root + p for p in ("/de/de/", "/de-de/", "/de_de/", "/de/")]
            for de_url in dict.fromkeys(cands):           # unique, keep order
                time.sleep(self.delay)
                de_home, de_html = fetch(de_url, "home")
                if de_html is not None and de_home["lang"] == "de":
                    home["page_type"], home["priority"] = "home_en_replaced", 9
                    recs.append(de_home)
                    base, html = de_home["final_url"] or de_url, de_html
                    soup = BeautifulSoup(html, "html.parser")
                    break

        # 2. collect same-site links and rank them
        host = norm_host(base)
        site_host = host
        m = LOCALE_PREFIX.match(urlparse(base).path)
        base_prefix = m.group(0).lower().rstrip("/") + "/" if m else ""
        seen = {url_key(u) for u in (start, base, home.get("final_url") or start)}
        cand = {}
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            if not href or href.startswith("#") or SKIP_EXT.search(href):
                continue
            url = urldefrag(urljoin(base, href))[0]          # keep trailing "/" (robots.txt rules use it)
            key = url_key(url)
            pu = urlparse(url)
            if norm_host(url) != host or key in seen or unquote(pu.path).rstrip("/").lower() in HOME_ALIASES:
                continue
            if LANG_SWITCH.search(pu.path) or LANG_SWITCH.search(pu.query):
                continue
            # international sites: stay inside the chosen country/language part (e.g. /de-de/ or /de/de/),
            # and do not follow other country versions (/at/de, /be/nl, /jp/, ...)
            if base_prefix and not pu.path.lower().startswith(base_prefix):
                continue
            if not base_prefix and LOCALE_PREFIX.match(pu.path):
                continue
            pt = page_type(pu.path + "?" + pu.query, a.get_text(" ", strip=True))
            if pt and key not in cand:
                cand[key] = (PRIORITY[pt], len(urlparse(url).path), pt, a.get_text(" ", strip=True), url)
        ranked = sorted(cand.values(), key=lambda v: (v[0], v[1]))[: self.max_sub]

        # 3. subpages
        for _, _, pt, anchor, url in ranked:
            time.sleep(self.delay)
            rec, _ = fetch(url, pt, anchor)
            recs.append(rec)
        return recs


def load_sites(paths):
    frames = []
    for p in paths:
        d = pd.read_parquet(p) if p.endswith(".parquet") else pd.read_excel(p)
        d["source_file"] = os.path.basename(p)
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    if "website_ok" in d.columns:
        d = d[d["website_ok"]]          # only verified own websites
    d = d[d["website"].notna() & (d["website"].str.len() > 4)]
    return sorted(d["website"].str.strip().unique())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", default=INPUTS, help="parquet/xlsx files with a 'website' column")
    ap.add_argument("--out", default=str(SCRAPE))
    ap.add_argument("--contact", required=True, help="your e-mail, sent in the user agent")
    ap.add_argument("--max-subpages", type=int, default=10)
    ap.add_argument("--delay", type=float, default=1.5, help="seconds between pages of the SAME site")
    ap.add_argument("--workers", type=int, default=8, help="sites scraped in parallel")
    ap.add_argument("--limit", type=int, default=0, help="only the first N sites (for testing)")
    ap.add_argument("--sample", type=int, default=0, help="a random sample of N sites (for testing, fixed seed)")
    ap.add_argument("--retry-errors", action="store_true", help="try again the sites whose home page failed")
    ap.add_argument("--only-sites", help="text file with websites (one per line) to scrape again, even if done")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    pages_f, done_f, err_f = (os.path.join(a.out, n) for n in ("pages.jsonl", "done_sites.txt", "errors.tsv"))
    done = set(open(done_f, encoding="utf-8").read().split()) if os.path.exists(done_f) else set()
    if a.retry_errors and os.path.exists(err_f):
        failed = {l.split("\t")[0] for l in open(err_f, encoding="utf-8") if l.strip()}
        done -= failed
        os.replace(err_f, err_f + ".old")
    if a.only_sites:
        wanted = {l.strip() for l in open(a.only_sites, encoding="utf-8") if l.strip()}
        sites = [s for s in load_sites(a.input) if s in wanted]
    else:
        sites = [s for s in load_sites(a.input) if s not in done]
    if a.sample:
        import random
        sites = random.Random(42).sample(sites, min(a.sample, len(sites)))
    elif a.limit:
        sites = sites[: a.limit]
    print(f"{len(done)} sites already done, {len(sites)} to scrape")

    ua = f"BHT-MasterThesis-NACE-research/1.0 (non-commercial research; contact: {a.contact})"
    scraper = SiteScraper(ua, a.delay, a.max_subpages)
    lock = threading.Lock()
    t0, n_ok = time.time(), 0

    def work(site):
        try:
            return site, scraper.scrape(site)
        except Exception as e:
            return site, [{"website": site, "url": site, "page_type": "home", "priority": 0,
                           "error": f"crash: {type(e).__name__}", "text": "", "n_words": 0}]

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures = [ex.submit(work, s) for s in sites]
        for i, fut in enumerate(as_completed(futures), 1):
            site, recs = fut.result()
            with lock:
                with open(pages_f, "a", encoding="utf-8") as f:
                    for r in recs:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                home_err = recs[0].get("error")
                if home_err:
                    with open(err_f, "a", encoding="utf-8") as f:
                        f.write(f"{site}\t{home_err}\n")
                else:
                    n_ok += 1
                with open(done_f, "a", encoding="utf-8") as f:
                    f.write(site + "\n")
            if i % 25 == 0 or i == len(sites):
                el = time.time() - t0
                print(f"{i}/{len(sites)} sites | home page ok: {n_ok} | {el/60:.1f} min | "
                      f"~{el/i*(len(sites)-i)/3600:.1f} h left", flush=True)


if __name__ == "__main__":
    main()
