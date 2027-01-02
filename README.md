# Predicting Industrial Waste Heat Profiles from Sector Classification

Master's thesis · Yüsra Senem · MSc Data Science, Berliner Hochschule für Technik (BHT) · in cooperation with DLR

**Part 1 – NACE / WZ 2025 classification:** predict the economic sector (WZ 2025 = NACE Rev. 2.1) of German
industrial companies from text (scraped website text, business purpose from the commercial register) and
other company information.
**Part 2 – waste heat profiles:** use the predicted sector to predict waste heat profiles of the companies in
the Plattform für Abwärme (PfA) register. *(in progress)*

The cleaning of the PfA register is a separate project:
[pfa_for_wasteheat_data_cleaning](https://github.com/YusraSenem34/pfa_for_wasteheat_data_cleaning).

## Data availability

The data are **not** part of this repository.

| Data | Source | Access |
|---|---|---|
| `pfa_cleaned_geo.parquet` | PfA waste heat register (export 13.05.2025), cleaned by the project above | from the cleaning project |
| `DE_is_industrial_full.parquet`, `pfa_linked_full.parquet` | geoextract company database: merges MaStR, OpenStreetMap, EU emissions register (IED), commercial register, Wikidata, Overture and the PfA register per company | password-protected API, access granted by the thesis supervision |
| website texts | public company websites, scraped by `scripts/03_scrape_websites.py` (robots.txt respected) | re-scrape with the script |

The code documents every step from these files to the results, so the results can be rebuilt by anyone
with access to the same raw data.

## Structure

```
src/                  shared code, used by notebooks and scripts
  nace_common.py        data preparation (inputs I1-I4, leakage rule, one company per website) and metrics
  nace_baseline.py      baseline models: most common class, TF-IDF + linear SVM
scripts/              long-running steps or steps that need the internet; run from the repository folder
notebooks/            one notebook per step: method, results, figures (HTML export for supervisors)
tools/manual_check/   Excel export, random samples, hand-check of labels by a second person
data/                 NOT in Git
  raw/                  downloaded data, never changed
  interim/              built from raw: labelled data sets (nace_labels/), scraped pages (scraping/)
  processed/            model inputs: *_web.parquet, tabular_features.parquet
  manual_check/         Excel files for manual checks (contain company names)
results/<notebook>/   small result files: metrics, leaderboards, feature importance, settings (in Git);
                      prediction files with company names are not in Git
models/<notebook>/    large trained models, NOT in Git
figures/              figures for the thesis text
```

## Steps, in order

All commands are run from the repository folder.

| Step | Code | Input | Output | Run time |
|---|---|---|---|---|
| 01 | `scripts/01_download_geoextract.py extract` and `... pfa-subset` | API (needs `.env`) | `data/raw/geoextract/` | minutes |
| – | copy `pfa_cleaned_geo.parquet` from the cleaning project | | `data/raw/` | |
| 02 | `scripts/02_build_labels.py` | `data/raw/` | `data/interim/nace_labels/` (training pool, PfA test set, `report.md`) | minutes |
| 03 | `scripts/03_scrape_websites.py --contact <e-mail>` (+ `--retry-errors`; `03b_find_relocated.py` and `--only-sites` for sites redirected by location) | `data/interim/nace_labels/` | `data/interim/scraping/` | ~11 h |
| 04 | `scripts/04_build_web_text.py` | `data/interim/` | `data/processed/*_web.parquet` | minutes |
| 05 | `scripts/05_build_tabular_features.py` | `data/raw/geoextract/` | `data/processed/tabular_features.parquet` | minutes |

| Notebook | What it shows | Where to run |
|---|---|---|
| `01_exploratory_analysis` | the cleaned PfA waste heat register (size, energy, temperature, profiles, location) | laptop |
| `02_labels_and_data` | labels (WZ 2025 groups from MaStR), class distribution, leakage check | laptop |
| `03_web_scraping` | scraping rules, success rate, pages, languages, final website texts | laptop |
| `04_nace_models_division` | baseline models (TF-IDF + linear SVM), inputs I1-I4, classification report, PR curves, first AutoGluon runs | laptop (~1.5 h) |
| `05_autogluon_features` | AutoGluon with text, company features, or both; feature importance; PR curves | BHT cluster (hours) |
| `06_model_comparison` | all models side by side with 95 % bootstrap confidence intervals; paired tests SVM vs AutoGluon and I1 vs I2 vs I3 (no training, uses saved predictions) | laptop (~2 min) |
| `07_svm_tuning` | tuning the TF-IDF + linear SVM with 5-fold grouped cross-validation (C, class weights, text settings, company-name block); final scores on the PfA test set | BHT cluster (~2-4 h) |
| `08_fasttext` | fastText classifier (Joulin et al. 2017) with the same 5-fold grouped cross-validation (word pairs, character pieces, epochs, company name); final scores on the PfA test set (3 seeds) | BHT cluster (~1-3 h) |

Before sharing a notebook: *Restart & Run All*, then save, so that code and outputs belong together.

## Setup

```bash
python -m venv venv
venv\Scripts\activate                 # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
```

On the BHT cluster (no GPU needed for notebook 05), install the smaller CPU-only PyTorch first:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip freeze > requirements-lock.txt     # exact versions of the run; commit this file
```

Check that all data files are in place: `python tools/check_setup.py`.

For step 01, copy `.env.example` to `.env` and fill in the address and password. `.env` is never committed.
