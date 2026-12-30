"""
Baseline models for NACE / WZ 2025 prediction, used by notebook 04 (and tools/manual_check/export_for_excel.py).
Same data preparation as all other models: nace_common.load_data.

Models
  M0   most common class (floor)
  M1   TF-IDF (word 1-2 grams + character 3-5 grams) + linear SVM          (Jani 2025; Kühnemann et al. 2020)
  M1b  same features + logistic regression  (optional, with_lr=True; slower) (Destatis in Beuter et al. 2025)

Input sets: I1 website, I2 business purpose, I3 both, I4 both + company name
Test sets:
  VAL       20% of the training pool, split BY WEBSITE
  PFA       the PfA test set (real use case)
  *_both    only companies with BOTH website and business purpose text (fair comparison of I1/I2/I3)

The models are trained and evaluated in notebooks/04_nace_models_division.ipynb.
"""
import time
import numpy as np, pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from nace_common import SEED, load_data, evaluate


def vectorizers():
    return [TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                            max_features=300_000, dtype=np.float32),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True,
                            max_features=300_000, dtype=np.float32)]


def top3(scores, classes):
    return classes[np.argsort(-scores, axis=1)[:, :3]]


def run(train, test, inp, testset, level, with_lr, preds_out=None):
    tr, te = train[train[inp].str.len() > 0], test[test[inp].str.len() > 0]
    if len(te) == 0 or len(tr) < 50:
        return []
    out = []
    common = tr["label"].value_counts().index.to_numpy()
    out += evaluate(te["label"], np.tile(common[:3], (len(te), 1)), level, "M0 most common", inp, testset)
    t0 = time.time()
    vecs = vectorizers()
    Xtr = hstack([v.fit_transform(tr[inp]) for v in vecs]).tocsr()
    Xte = hstack([v.transform(te[inp]) for v in vecs]).tocsr()
    svm = LinearSVC(C=0.5, class_weight="balanced", random_state=SEED).fit(Xtr, tr["label"])
    top = top3(svm.decision_function(Xte), svm.classes_)
    out += evaluate(te["label"], top, level, "M1 TF-IDF + linear SVM", inp, testset)
    if preds_out is not None:
        p = te[["company_key", "name", "website", "label"]].copy()
        p[["pred_1", "pred_2", "pred_3"]] = top
        p.to_csv(preds_out, index=False)
    if with_lr:
        lr = LogisticRegression(C=10, max_iter=2000, class_weight="balanced", solver="saga").fit(Xtr, tr["label"])
        out += evaluate(te["label"], top3(lr.predict_proba(Xte), lr.classes_), level,
                        "M1b TF-IDF + log. regression", inp, testset)
    print(f"  {testset:8s} {inp}: train {len(tr):5d}  test {len(te):5d}  ({time.time() - t0:.0f} s)", flush=True)
    return out
