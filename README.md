# FC Barcelona: research-grade expected goals and pressing models

A personal analytics project built only on open data:
- **StatsBomb** event and 360 freeze-frame data.
- **SkillCorner** broadcast tracking.

It combines published research architectures:
- **xG model:** a monotone gradient-boosting model and a reflection-invariant graph neural network over the shot freeze-frame. The two are stacked, then beta-calibrated, and benchmarked against StatsBomb's own xG.
- **Pressing:** tracking-derived pressing metrics, with three pressure models that are calibrated against StatsBomb's annotated pressure events.

> **Season scope.** The most recent Barça men's season in open data is **La Liga 2020/21**, which has 360 data for all 35 matches. Tracking data is only openly available for the two **2019/20 Clásicos** (SkillCorner's first open release). No trustworthy open source covers 2025/26 at this level of detail.

## Results at a glance
| | Ours (stack + beta) | StatsBomb xG | Distance+angle |
|---|---:|---:|---:|
| Barça 2020/21 held out, log loss (827 shots) | 0.3013 | 0.2968 | 0.3348 |
| Training pool out-of-fold, log loss (64,995 shots) | **0.2553** | 0.2605 | 0.2902 |
| Held-out competitions where we beat StatsBomb | **7 of 8** | | |

- **Barça test season:** the stack's difference from StatsBomb is +0.005 log loss, 95% match-bootstrap CI [−0.004, +0.014], so the two are statistically level.
- **Pressing models:** tracking pressures agree with StatsBomb's annotated pressures at F1 0.65; the best rule is a 3 m distance.
- **Clásicos:** Barça counter-pressed within 5 s after 71% and 67% of ball losses, against 58% and 58% for Madrid.
- **2020/21 season:** Barça won the ball back within 5 s after 27.2% of their pressures, against 23.2% expected by a model trained on 77,784 pressures.

See [`reports/report.md`](reports/report.md) for the full write-up, figures and research lineage.

## Project layout
```
configs/            pinned data sources (commit SHAs), match ids
scripts/            build_data.py -> train_xg.py -> train_extras.py -> run_pressing.py -> run_season_pressing.py
src/barca_analytics/
  data/             StatsBomb + SkillCorner loaders, coordinate systems
  xg/               features, GBM, GNN, stacking/calibration, evaluation, Bayesian finishing, PSxG
  pressing/         tracking preprocessing, ETSY-style sync, pressure models, metrics, season events, success model
  viz/              plotting style (validated colour palette)
notebooks/          01-08: the analysis story, executed end-to-end
tests/              geometry, calibration, GNN reflection invariance, sync offset recovery, pressure models
reports/            report.md + figures; dashboard_data/ = compact JSON behind the interactive dashboard
```

## Reproduce
```bash
python -m venv .venv && .venv/Scripts/activate        # Windows
pip install -r requirements.txt
python scripts/build_data.py          # downloads pinned StatsBomb data (~1.5 GB gz cache), builds parquet tables
python scripts/train_xg.py            # features, GBM, GNN, stack, calibration, experiments
python scripts/train_extras.py        # Bayesian finishing skill + post-shot xG
python scripts/run_pressing.py        # SkillCorner Clasicos: sync, pressure-model calibration, metrics
python scripts/run_season_pressing.py # 2020/21 event/360 pressing + pressure-success model
python scripts/export_dashboard.py    # compact JSON for the interactive dashboard (reports/dashboard_data)
pytest -q
jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

## Data and attribution
- **StatsBomb open data** (repository `hudl/open-data`, pinned commit in `configs/sources.yaml`). It is free for non-commercial use under the StatsBomb open data user agreement. Data: StatsBomb (Hudl).
- **SkillCorner open data**, original 2020 release (repository `SkillCorner/opendata`, pinned commit `1b99d40`). Data: SkillCorner.

Raw data is not redistributed in this repository; the scripts download it from the pinned commits.
