"""
Shared data preparation and evaluation for all NACE / WZ 2025 models,
so that every model (baseline, AutoGluon, later BERT / LLM) uses exactly the same data and metrics.

Steps in load_data():
  1. build the input texts I1-I4
  2. choose the label level: "division" (2 digits) or "group" (3 digits)
  3. remove leakage: training companies whose website or company key is also in the PfA test set
  4. one company per website in the training data:
       - several companies share a website -> they have the SAME website text
       - same label  -> keep one company (the first by company key)
       - different labels -> drop all of them (same text, different answers only confuses a model)
"""
import numpy as np
import pandas as pd

SEED = 42
# WZ 2025 / NACE Rev. 2.1: division -> section
SECTION_RANGES = [("A", 1, 3), ("B", 5, 9), ("C", 10, 33), ("D", 35, 35), ("E", 36, 39), ("F", 41, 43),
                  ("G", 46, 47), ("H", 49, 53), ("I", 55, 56), ("J", 58, 60), ("K", 61, 63), ("L", 64, 66),
                  ("M", 68, 68), ("N", 69, 75), ("O", 77, 82), ("P", 84, 84), ("Q", 85, 85), ("R", 86, 88),
                  ("S", 90, 93), ("T", 94, 96), ("U", 97, 98), ("V", 99, 99)]


def section(div):
    d = int(str(div)[:2])
    return next((s for s, lo, hi in SECTION_RANGES if lo <= d <= hi), "?")


def _first_words(t, n):
    return " ".join(t.split()[:n]) if isinstance(t, str) else ""


def build_texts(d, max_words=2000):
    web = np.where(d["web_ok"], d["web_text_lower"].map(lambda t: _first_words(t, max_words)), "")
    reg = d["hr_objective"].fillna("").str.lower()
    reg = reg.where(reg.str.len() > 20, "")
    name = d["name"].fillna("").str.lower()
    d = d.assign(t_web=web, t_reg=reg, t_name=name)
    d["has_web"] = d["t_web"].str.len() > 0
    d["has_reg"] = d["t_reg"].str.len() > 0
    d["I1"] = d["t_web"]                                            # website only
    d["I2"] = d["t_reg"]                                            # business purpose only
    d["I3"] = (d["t_reg"] + " | " + d["t_web"]).str.strip(" |")     # both
    d["I4"] = (d["t_name"] + " | " + d["I3"]).str.strip(" |")       # both + company name
    return d


def load_data(train_path, test_path, level="division", max_words=2000, verbose=True):
    train = build_texts(pd.read_parquet(train_path), max_words)
    test = build_texts(pd.read_parquet(test_path), max_words)
    for d in (train, test):
        d["label"] = d["division"].astype(str) if level == "division" else d["wz_label"].astype(str)
    log = {}

    # 3. leakage with the PfA test set
    leak = train["website"].isin(set(test["website"].dropna())) | train["company_key"].isin(set(test["company_key"]))
    log["removed_overlap_with_test"] = int(leak.sum())
    train = train[~leak].reset_index(drop=True)

    # 4. one company per website
    has_site = train["website"].notna() & (train["website"].fillna("").str.len() > 4)
    n_labels = train["label"].groupby(train["website"].where(has_site)).transform("nunique")
    conflict = has_site & (n_labels.fillna(1) > 1)
    log["removed_shared_site_conflicting_labels"] = int(conflict.sum())
    train = train[~conflict].sort_values("company_key")
    dup = train["website"].notna() & train.duplicated("website", keep="first")
    log["removed_shared_site_duplicates"] = int(dup.sum())
    train = train[~dup].reset_index(drop=True)
    log["training_companies"] = len(train)
    log["test_companies"] = len(test)
    if verbose:
        for k, v in log.items():
            print(f"  {k}: {v}")
    return train, test.reset_index(drop=True), log


def evaluate(y_true, top, level, model, inp, testset):
    """top: array (n, 3) with the 3 best labels per company, best first."""
    y_true = np.asarray(y_true, dtype=str)
    levels = [("group", lambda g: g), ("division", lambda g: g[:2]), ("section", lambda g: section(g))]
    if level == "division":
        levels = levels[1:]
    rows = []
    for name, f in levels:
        t = np.array([f(g) for g in y_true])
        p1 = np.array([f(g) for g in top[:, 0]])
        in3 = np.array([ti in {f(g) for g in row} for ti, row in zip(t, top)])
        from sklearn.metrics import accuracy_score, f1_score
        rows.append({"test_set": testset, "input": inp, "model": model, "level": name, "n": len(t),
                     "top1_acc": round(accuracy_score(t, p1), 3), "top3_acc": round(float(in3.mean()), 3),
                     # macro F1 over the divisions that occur in the test set
                     "macro_f1": round(f1_score(t, p1, average="macro", labels=np.unique(t), zero_division=0), 3),
                     # scikit-learn default: also divisions that were only PREDICTED (each adds an F1 of 0)
                     "macro_f1_all": round(f1_score(t, p1, average="macro", zero_division=0), 3)})
    return rows


# ---------------------------------------------------------------- uncertainty (bootstrap)
def _metrics(t, p1, in3):
    from sklearn.metrics import precision_recall_fscore_support
    prec, rec, f1, _ = precision_recall_fscore_support(t, p1, average="macro", zero_division=0)  # scikit-learn default
    wprec, _, wf1, _ = precision_recall_fscore_support(t, p1, average="weighted", zero_division=0)
    # weighted recall is not listed: with one predicted division per company it is always equal to top-1 accuracy
    return {"top1_acc": float((t == p1).mean()), "top3_acc": float(in3.mean()),
            "macro_precision": prec, "macro_recall": rec, "macro_f1_all": f1,
            "weighted_precision": wprec, "weighted_f1": wf1}


def _as_arrays(y_true, top):
    t = np.asarray(y_true, dtype=str)
    top = np.asarray(top, dtype=str)
    return t, top[:, 0], (top == t[:, None]).any(axis=1)


def scores(y_true, top):
    """Metrics of one model on one test set (no bootstrap): top-1/top-3 accuracy, macro precision/recall/F1,
    weighted precision/F1. top: array (n, 3) with the 3 best labels per company, best first."""
    return _metrics(*_as_arrays(y_true, top))


def bootstrap_ci(y_true, top, n_boot=1000, seed=SEED, alpha=0.05):
    """95 % percentile bootstrap intervals (Efron & Tibshirani 1993) for top-1/top-3 accuracy, macro precision,
    macro recall, macro F1 (scikit-learn default: averaged over all divisions in the test set or the predictions)
    and weighted precision and F1 (weighted by the number of test companies per division). Each round draws len(y_true) companies WITH replacement from the
    test set and recomputes the metrics from the saved predictions (no new predictions are made).
    Note on macro metrics: a division with only 1-2 test companies is missing from some rounds, so the macro
    average then covers fewer divisions; macro intervals are therefore approximate (accuracy is not affected).
    Returns a DataFrame: metric | value (on the full test set) | low | high."""
    t, p1, in3 = _as_arrays(y_true, top)
    rng = np.random.default_rng(seed)
    point = _metrics(t, p1, in3)
    rounds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        rounds.append(_metrics(t[i], p1[i], in3[i]))
    r = pd.DataFrame(rounds)
    return pd.DataFrame({"value": point, "low": r.quantile(alpha / 2), "high": r.quantile(1 - alpha / 2)})


def paired_bootstrap(y_true, top_a, top_b, n_boot=1000, seed=SEED, alpha=0.05):
    """Paired bootstrap for the difference A - B on the SAME companies (Koehn 2004; Dror et al. 2018):
    every round draws the same companies for both models. If the interval of the difference does not
    contain 0, the difference is unlikely to be due to which companies happen to be in the test set.
    Returns a DataFrame: metric | difference | low | high | share of rounds with A > B."""
    t, a1, a3 = _as_arrays(y_true, top_a)
    _, b1, b3 = _as_arrays(y_true, top_b)
    rng = np.random.default_rng(seed)
    pa, pb = _metrics(t, a1, a3), _metrics(t, b1, b3)
    rounds = []
    for _ in range(n_boot):
        i = rng.integers(0, len(t), len(t))
        ma, mb = _metrics(t[i], a1[i], a3[i]), _metrics(t[i], b1[i], b3[i])
        rounds.append({k: ma[k] - mb[k] for k in ma})
    r = pd.DataFrame(rounds)
    return pd.DataFrame({"difference": {k: pa[k] - pb[k] for k in pa},
                         "low": r.quantile(alpha / 2), "high": r.quantile(1 - alpha / 2),
                         "share A > B": (r > 0).mean()})
