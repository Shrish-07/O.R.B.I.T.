# No Robust Ideology Premium in New York City Home Prices

This repository studies how district-level voting patterns relate to log nominal sale prices using 520,365 New York City sales from 2016 through 2025 across 51 council districts. The three measures are the Democratic two-party and all-candidate shares in mayoral elections and the Democratic two-party share in presidential elections. With district fixed effects alone, the estimates are +0.74, −0.50, and −1.98, respectively. All three are significant under wild-cluster bootstrap inference. A placebo using the citywide election-wave means reproduces the signs. Adding sale-year effects removes significance for all three measures. The study finds no robust ideology premium. [Fixed-effects results](results/robustness_checks_v3.json) · [Time-trend placebo](results/time_trend_placebo_v3.json)

This branch preserves the analysis and artifacts as of manuscript submission. Later maintenance takes place on other branches.

## Repository layout

```text
.github/workflows/       CI checks
.gitignore               Local inputs and generated outputs excluded from Git
app/                     Streamlit property exploration and scenario interface
archive/                 Historical audit scripts and snapshots
config/                  Pipeline settings and feature blacklist
data/DATA_MANIFEST.json  Input provenance and canonical build metadata
docs/                    Feature reference, diagnostic plots and supplemental assets
experiments/             Registry, champion selection and evaluation metrics
legacy/                  Historical standalone pipeline and outputs
logs/actions.log         Experiment-selection audit trail
models/                  Training scripts, feature and SHAP summaries, and LightGBM models
notebooks/               Reference raw-data validation notebook
results/                 Tracked analyses, verifier statuses and dated run reports
scripts/                 Reporting and release utilities
src/                     Data preparation, analysis, causal designs, figures and checks
tables/                  Robustness and spatial table fragments
Dockerfile               Container definition for the Streamlit interface
LICENSE                  MIT license
main.py                  Ordered pipeline stage registry and runner
PAPER_TO_CODE_MAP.md     Historical analysis-to-code map
README.md                Repository and replication guide
requirements.txt         Pinned Python dependencies
VERIFICATION_REPORT.md   Historical verification record
```

The root-level [paper-to-code map](PAPER_TO_CODE_MAP.md) and [verification report](VERIFICATION_REPORT.md) retain historical references. Use the asset mapping below for the submitted table and figure numbers. The [feature dictionary](docs/FEATURE_DICTIONARY.md) describes the model features.

## Data sources & provenance

Obtain the original snapshots separately from the agencies listed below. Use the filenames and boundary vintages recorded in the repository. Current downloads can differ from those snapshots. A fresh clone includes the [data manifest](data/DATA_MANIFEST.json), result summaries, model feature and SHAP JSONs, and the two LightGBM model files. Supply raw inputs, processed and canonical Parquets, temporal splits, ignored model artifacts, and any ignored inputs for the stages you run. [.gitignore](.gitignore)

| Source | Snapshot or identifier |
|---|---|
| NYC Department of Finance | `NYC_Citywide_Annualized_Calendar_Sales_Update_20260910.csv`, with 845,607 records for 2016–2025. [Manifest](data/DATA_MANIFEST.json) |
| NYC Department of City Planning | `Primary_Land_Use_Tax_Lot_Output_(PLUTO)_20260105.csv`, version 25v3.1. [Manifest](data/DATA_MANIFEST.json) |
| NYC Board of Elections | Election-district returns for mayor in 2017, 2021, and 2025 and president in 2016, 2020, and 2024. Council election recaps cover 2013, 2017, 2021, and 2025. [Returns normalization](src/data_pipeline/normalize_ed_results.py) · [Vote-share construction](src/data_pipeline/build_ideology_scores_v2.py) · [Council recap sources](src/data_pipeline/build_council_election_margins.py) |
| NYC Department of City Planning boundaries | Current council shapefile `NYC_City_Council_Districts.shp`, election-district release `25d`, and historical releases `nyed_16a`, `nyed_18a`, `nyed_20a`, and `nycc_13a`. [Historical crosswalk](src/data_pipeline/build_legacy_ed_crosswalk.py) · [Crosswalk audit](results/crosswalk_audit.json) |
| NYC City Council | City of Yes for Housing Opportunity roll call, ULURP `N 240290 ZRY`, adopted December 5, 2024. [Roll-call builder](src/data_pipeline/build_city_of_yes_roll_calls.py) |

Appendix Table A1 gives the sample funnel. Keeping sales above $10,000 and dropping exact duplicates leaves 566,956 sales. The main analysis uses 520,365 sales with complete controls. The main specifications that require unit counts use 355,480 sales, and the restricted analysis uses 469,697. [Sample funnel](results/sample_funnel.json) · [Fixed-effects results](results/robustness_checks_v3.json)

## Setup and run

Use Python 3.13, as configured in [CI](.github/workflows/ci.yml). Run these PowerShell commands from the root of a separate copy populated with the replication inputs. The data check only tests whether the listed locations are populated. On Windows, clone and install under a short path. A deep checkout, including inside a synced folder, can make pip hit the 260-character path limit.

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --list
python main.py --check-data
python main.py --stage sanity_check
```

For a full run, invoke `main.py` without stage filters. The first stage checks an existing canonical v2 dataset and the production crosswalk stage reads the existing election-to-council crosswalk. The full sequence reads the [original IV results](results/causal/iv_district_fe_results.json) and [earlier OLS verification output](results/round5_part_H_ols.json) before their writers run. Supply the canonical v2 dataset and the processed crosswalk before running. Check the stage registry before running a stage independently. The runner writes stage logs and a latest-run report under `results/`, plus a dated report for an unfiltered run. The October full run passed all 86 stages in about 51 minutes, based on the recorded stage times. [Stage registry](main.py) · [Dated run report](results/PIPELINE_RUN_REPORT_full_20261030.md)

| Stage group | Inputs and outputs |
|---|---|
| Input checks and data preparation | Normalize election returns, validate or build crosswalks, audit ballot lines and boundary matches, construct vote shares, join sales to PLUTO, and build canonical data and temporal splits. The v2 stages add alternative measures and vintage matching. The v3 stages add area-weighted and dominant-district assignments for split election districts and extend canonical v2. [v3 provenance](results/canonical_v3_provenance.json) |
| Training and evaluation | Fit seven model variants using the temporal splits and record held-out diagnostics and the selected model. The recorded tuned Random Forest MAE is 0.4016 in log-price units. [Champion record](experiments/champion.json) · [Feature exclusions](config/feature_blacklist.yaml) |
| Statistical and causal analyses | Use the canonical data, district crosswalks, and election or roll-call inputs for OLS, fixed-effects robustness, placebos, spatial dependence, close-election IV, and City of Yes difference-in-differences. Use the trained models for SHAP, prediction intervals, and counterfactual simulations. [Analysis code](src/analysis/) · [Causal code](src/causal/) |
| Assets and verification | Generate reports, plots, and table fragments from the results and supporting inputs, run the individual verifiers, then aggregate their statuses. [Report and asset stages](main.py) |

## Table and figure inputs

The [manuscript asset generator](src/figures/generate_manuscript_assets.py) writes 17 table fragments and four figures under the ignored `docs/manuscript_assets/` directory. The [supplemental asset generator](src/figures/generate_paper_assets.py) writes separate files to [docs/paper_assets/](docs/paper_assets/). Its model, SHAP, and scenario fragments feed Appendix Tables A9 and A10. [Supplemental manifest](docs/paper_assets/manifest.json)

| Manuscript item | Principal inputs |
|---|---|
| Table 1, ideology measures | First-built district means from `data/processed/ideology_by_council_v2.parquet` and `data/processed/ideology_pres_by_council.parquet`, plus the ballot-line audit. [Audit](results/ideology_line_audit.json) |
| Table 2, baseline regressions | [Round 5 OLS](results/round5_part_H_ols.json), [original robustness](results/robustness_checks.json), and [v2 robustness](results/robustness_checks_v2.json). |
| Tables 3–4, specifications and placebo | [v3 robustness](results/robustness_checks_v3.json) and [time-trend placebo](results/time_trend_placebo_v3.json). |
| Table 5, spatial regressions | [v3 Moran statistics](results/morans_i_results_v3.json) and [v3 spatial regressions](results/spatial_regression_v3.json). |
| Tables 6–7, City of Yes and summary | [Original](results/causal/city_of_yes_did_results.json), [v2](results/causal/city_of_yes_did_results_v2.json), and [v3](results/causal/city_of_yes_did_results_v3.json) DiD estimates for Table 6. Table 7 uses v3 robustness and v3 DiD results. |
| Appendix Tables A1–A2, sample and election audits | [Sample funnel](results/sample_funnel.json) and v2 robustness for A1. Ballot-line and [original](results/crosswalk_audit.json) and [v3](results/crosswalk_audit_v3.json) crosswalk audits for A2. |
| Appendix Tables A3–A6, robustness | v2 and v3 robustness files for full and restricted samples, [pre-2024 estimates](results/robustness_pre2024_v3.json), and [hedonic estimates](results/hedonic_v3.json) with v3 robustness. |
| Appendix Tables A7–A8, IV | [Original IV](results/causal/iv_district_fe_results.json) and [rescue IV](results/causal/iv_district_fe_rescue_results.json) for A7. The [v2 local-linear results](results/causal/iv_district_fe_results_v2.json) for A8. |
| Appendix Tables A9–A10, prediction and simulations | Supplemental [model performance](docs/paper_assets/table2_model_performance.tex), [cross-model SHAP](docs/paper_assets/table_shap_cross_model.tex), and [scenario summaries](docs/paper_assets/table_scenario_summary.tex). These draw on the experiment registry, champion, model SHAP JSONs, and by-model scenario CSVs. |
| Figure 1, ideology time paths | First-built district means from the mayoral and presidential ideology Parquets. |
| Figures 2–3, specification curve and placebo | v3 robustness for Figure 2. Time-trend placebo and v3 robustness for Figure 3. |
| Figure 4, City of Yes | Original, v2 and v3 DiD results for the event study and design comparisons. |

The four figures embedded in the submitted manuscript came from a separate plotting source. The pipeline figures use the same underlying analysis data and differ in layout, pixel dimensions, and file bytes.

## Verification

The [committed summary](results/verification_summary.json) records **841 checks across 27 of 27 verifiers, with zero mismatches**. The manuscript verifier recorded a single **SKIPPED** check because the LaTeX source was unavailable. With `MANUSCRIPT_TEX` set and the optional anonymous-release report absent, the verified run recorded **865 checks across 27 of 27 verifiers, with zero mismatches**, including **26 manuscript checks**. The manuscript verifier compares generated table cells and selected headline values against the external LaTeX. The repository hygiene verifier needs the ignored `config/scrub_terms.txt` and `archive/FULL_PAPER_FACT_CHECK.md` files.

For a standalone manuscript check, let `$manuscript` be the path to your local LaTeX file outside the repository. Supply the processed vote-share Parquets and `results/regression_table.csv` for asset generation, and `data/processed/city_of_yes_roll_calls.parquet` for the verifier. The generator also reads the tracked results and supplemental fragments.

```powershell
$env:MANUSCRIPT_TEX = (Resolve-Path -LiteralPath $manuscript).Path
python src/figures/generate_manuscript_assets.py
python src/verification/verify_manuscript_tables.py
```

To aggregate the verifier statuses after a full run, use the command below. The gate checks for missing or mismatching statuses and rejects files older than the run-start marker when it exists. A single-stage run updates that marker, so use a complete run's artifacts when checking the gate.

```powershell
python src/ops/verification_summary.py
```

## Reproducibility and limitations

- The [wild-cluster bootstrap](src/analysis/wild_cluster_inference.py) uses Webb weights, 9,999 replications, and seed 42. The [v3 Moran permutation test](src/analysis/compute_morans_i_v3.py), [Random Forest](models/training/train_random_forest.py), [CatBoost](models/training/train_catboost.py), and [SHAP sampling](src/ops/shap_tiers.py) also use seed 42.
- In the scratch comparison, numeric research results in the results JSONs differed by at most about `2e-15`. Retraining writes new experiment IDs and run metadata. The ignored prediction-interval Parquets vary because [the residual draw](src/analysis/confidence_intervals.py) calls `np.random.choice` without a seed. Run in a separate copy to keep tracked outputs and [the run audit trail](logs/actions.log) intact.
- The vote shares are district-level proxies. Ballot lines, changes to district boundaries, and the treatment of split election districts affect their interpretation. The primary district-FE close-election IV is unidentified. Some relaxed specifications are identified, but the instruments are weak and the estimates imprecise. The City of Yes design uses council votes as a preference proxy. Matching the pre- and post-periods gives a DiD estimate of −0.0004 with a 95% interval of −0.035 to 0.034. [IV results](results/causal/iv_district_fe_results.json) · [DiD results](results/causal/city_of_yes_did_results_v3.json)

## License

MIT. [License text](LICENSE)
