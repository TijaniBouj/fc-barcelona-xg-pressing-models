# FC Barcelona: expected goals and pressing from open data

*Personal project. Data: StatsBomb open data (Hudl) and SkillCorner open data. Not affiliated with FC Barcelona, StatsBomb/Hudl or SkillCorner.*

## Summary

- **The xG model matches StatsBomb's commercial xG on Barça's held-out 2020/21 season.**
  - The model is a monotone gradient-boosting model plus a reflection-invariant graph neural network over the shot freeze-frame, stacked and beta-calibrated.
  - Test log loss is 0.3013 against StatsBomb's 0.2968. The match-bootstrap difference is +0.005, 95% CI [−0.004, +0.014], so the two cannot be told apart.
  - It is far better than a distance+angle model (0.3348; the CI of the difference excludes zero).
- **It is better than StatsBomb's xG out of sample across the training pool and in most held-out competitions.**
  - On 64,995 shots with match-level cross-validation: log loss 0.2553 against 0.2605, AUC 0.819 against 0.810, ECE 0.002 against 0.010.
  - Holding out one competition at a time, it scores lower log loss in 7 of 8 competitions.
- **Pressing:** tracking-derived pressures agree with StatsBomb's human-annotated pressures at F1 0.65.
  - The best match is a *3 m* distance rule, tighter than the usual 5-yard intuition.
  - In both 2019/20 Clásicos Barça counter-pressed more often than Real Madrid: 71% and 67% of ball losses, against 58% and 58%.
  - Barça also reached the carrier faster: median 0.7 s against 1.1–1.4 s.
- **Season 2020/21 (events + 360):**
  - Barça press harder than their opponents: PPDA 5.9 against 10.1.
  - They win the ball back within 5 s after **27.2%** of pressures. A pressure-success model learned on 77,784 pressures expects 23.2% for the same situations, so Barça are about 4 points over expectation.

## 1. Data: what is open, and what it supports

| Source | What | Barça coverage used |
|---|---|---|
| StatsBomb events + shot freeze-frames | 2,651 men's matches, 66,854 shots (1,032 penalties) | La Liga 2004/05–2020/21 (Messi data biography), plus tournaments and the Big-5 2015/16 |
| StatsBomb 360 | 300 men's matches with full freeze-frames at every event | **all 35 Barça La Liga 2020/21 matches** |
| SkillCorner broadcast tracking, 10 fps | original 2020 release, 9 matches | **Barça 0-0 Real Madrid (18 Dec 2019), Real Madrid 2-0 Barça (1 Mar 2020)** |

**Scope.** La Liga 2020/21 is the most recent Barça men's season available as open data with player-position context, so it is the evaluation season. No trustworthy open source has comparable data for 2025/26. All downloads are pinned to fixed commits:
- StatsBomb: `hudl/open-data@4b73468`.
- SkillCorner: `SkillCorner/opendata@1b99d40`. That release has since been removed from the repository's main branch.

**A choice that made the model stronger.** Every StatsBomb shot carries a freeze-frame of player positions, in every season, not just the 360 ones. Defender-aware features therefore exist for the whole men's pool (~65k non-penalty shots, 2,616 matches), about 10× what a 360-only model would see.

## 2. Expected goals model

### Features (lineage)

| Family | Features | Inspired by |
|---|---|---|
| Geometry | distance, opening angle, lateral offset | classic xG |
| Shot cone | opponents and teammates inside the shot triangle | Lucey et al. 2015 (MIT Sloan) |
| Unblocked goal fraction | angular occlusion of the goal mouth by defender bodies (0.4 m outfield, 0.9 m GK) | this project |
| Lane open probability | Spearman-style time-to-intercept of the ball path by outfield defenders | Spearman et al. 2017; Spearman 2018 |
| GK coverage | share of the goal mouth the keeper can reach before the ball | adapted from the above |
| GK and pressure geometry | GK depth, distance to the shooter, offset from the shot line, nearest opponent, counts within 1/2/3 m | Anzer & Bauer 2021 |
| Context | assist type (cut-back, cross, through ball, …), previous action, possession tempo, rebound, game state, body part, technique | Decroos et al. 2019 (action context) |

Penalties are excluded from modelling and assigned their empirical conversion rate (0.742).

### Models
1. **Baseline:** logistic regression on distance and angle.
2. **GBM:** scikit-learn `HistGradientBoostingClassifier` with native categorical splits.
   - **Monotonic constraints:** xG ↓ distance, ↑ angle, ↑ unblocked fraction, ↑ lane open, ↓ blockers, ↓ GK coverage.
   - Tuned by 5-fold match-grouped CV.
3. **GNN:** a graph per shot (shooter, every freeze-frame player, two goal posts, fully connected, relative-geometry edge features).
   - 3 × GATv2 layers with residuals, attention pooling and a shooter-node readout, concatenated with a context MLP.
   - **Exact reflection invariance** through frame averaging over {identity, mirror}, as in TacticAI (Wang et al. 2024). This is unit-tested.
   - 5-fold out-of-fold predictions for stacking, then a 3-seed final ensemble; trained on a GTX 1650.
4. **Stack:** logistic regression on out-of-fold logits (weights 0.59 GBM, 0.42 GNN), then **beta calibration** (Kull et al. 2017) fitted on second-level out-of-fold predictions.

### Results

**Barça 2020/21, held out (827 non-penalty shots, 102 goals, 35 matches)**

| Model | Log loss | Brier | AUC | ECE | Cal. slope | Σ xG |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (distance + angle) | 0.3348 | 0.0976 | 0.724 | 0.024 | 0.99 | 91.7 |
| GBM (monotone) | 0.3003 | 0.0880 | 0.804 | 0.016 | 0.95 | 104.7 |
| GNN (GATv2, frame-averaged) | 0.3055 | 0.0888 | 0.792 | 0.017 | 0.93 | 100.4 |
| **Stack + beta calibration** | **0.3013** | **0.0880** | **0.801** | **0.012** | 0.95 | **102.2** |
| StatsBomb xG (benchmark) | 0.2968 | 0.0871 | 0.808 | 0.018 | 0.99 | 98.0 |

Match-bootstrap (2,000 resamples), difference from StatsBomb:
- **Final model:** log loss +0.0046, 95% CI [−0.0043, +0.0136]; Brier +0.0010 [−0.0018, +0.0038]. Not distinguishable.
- **Baseline:** +0.038 [+0.022, +0.053].

**Training pool, out-of-fold (64,995 shots)**

| Model | Log loss | AUC | ECE |
|---|---:|---:|---:|
| Baseline | 0.2902 | 0.744 | 0.012 |
| GBM | 0.2564 | 0.818 | 0.003 |
| GNN | 0.2576 | 0.815 | 0.005 |
| **Stack + beta** | **0.2553** | **0.819** | **0.002** |
| StatsBomb xG | 0.2605 | 0.810 | 0.010 |

**Leave-one-competition-out (GBM):** lower log loss than StatsBomb's xG in 7 of 8 held-out competitions.

| Held-out competition | Ours | StatsBomb |
|---|---:|---:|
| Serie A 15/16 | 0.2255 | 0.2299 |
| Ligue 1 15/16 | 0.2514 | 0.2567 |
| La Liga 15/16 | 0.2536 | 0.2555 |
| Premier League 15/16 | 0.2516 | 0.2529 |
| World Cup 2022 | 0.2568 | 0.2665 |
| World Cup 2018 | 0.2370 | 0.2373 |
| Indian Super League 21/22 | 0.2820 | 0.2899 |
| Euro 2024 (the exception) | 0.2267 | 0.2251 |

**Domain adaptation.** Adding Barça's first half of 2020/21 to training and testing on the second half barely changes log loss (0.3612 → 0.3603) but improves calibration (ECE 0.031 → 0.023). The pool already transfers well to Barça.

**What drives it.** By permutation importance on the test season, angle and GK–shooter distance dominate, then the new GK-coverage and unblocked-goal features. Partial-dependence plots confirm that every constrained relationship is monotone.

**Caveats.**
- StatsBomb's model is trained on far more proprietary data, which may include these matches, so the comparison favours StatsBomb.
- The stack improves on the GBM alone only slightly (pool 0.2553 against 0.2564; test level). The GNN's value is mainly as a second, structurally different view that stabilises calibration.

### Finishing skill (Bayesian, PyMC + nutpie)
- Model: `goal ~ Bernoulli(sigmoid(logit(xG) + θ_player))`, with `θ ~ N(0, σ)`, partially pooled.
- Convergence: R-hat ≤ 1.003, minimum ESS above 4,800.

**2020/21** (out-of-sample xG)
- Messi: 27 non-penalty goals from 21.0 xG. θ = +0.11, 90% HDI [−0.12, 0.39], P(θ > 0) = 0.76.
- No Barça player's effect is credibly different from zero in a single season (σ = 0.19). This is the honest answer for one season of shots.

**Messi, 2005/06 to 2020/21** (out-of-fold xG)
- **2012/13** is the clear peak: 42 goals from 23.3 xG, θ = +0.52 [0.21, 0.83].
- **2018/19** is also credible: 32 from 20.2, θ = +0.35 [0.06, 0.66].
- The posterior mean is above zero in 13 of 16 seasons.
- These are attenuated estimates: the xG model has seen Messi's other shots (Davis & Robberechts 2024).

### Post-shot xG and goalkeeping
- On-target shots only, with placement, keeper gap and geometry features.
- Test AUC 0.947, log loss 0.262 on 329 on-target shots.
- Ter Stegen 2020/21: 96 shots on target faced, 26 goals against 25.7 PSxG, so −0.3 goals prevented. That is about average for the season.

## 3. Pressing

### 3a. The two 2019/20 Clásicos (SkillCorner tracking)

**Synchronisation.** This follows ETSY (Van Roy, Cascioli & Davis 2023). The broadcast clock **jumps by about 5 s** at replays and cuts (25 and 30 jumps per match), so a single offset per half fails.
- Local clock offset: a rolling median of the per-event best match.
- Per-event refinement: within ±1.5 s, minimise d(ball, event) + d(actor, ball).
- Result: median event-to-ball distance 1.6 m and 1.9 m after sync (4.1 m with a constant offset).

**Three pressure models**, calibrated against StatsBomb's annotated Pressure events by maximising F1:

| Model | Best parameters | Precision | Recall (detectable) | F1 |
|---|---|---:|---:|---:|
| Distance | R = 3 m | 0.54 | 0.82 | **0.65** |
| Andrienko et al. 2017 (directional oval) | D_front 7 m, threshold 40 | 0.56 | 0.72 | 0.63 |
| Bekkers 2025 (pressing intensity, time-to-intercept) | p ≥ 0.7 within 1.5 s | 0.48 | 0.89 | 0.62 |

About 93% of StatsBomb pressures are "detectable", meaning the carrier is visible within ±1 s. Precision around 0.5 reflects that tracking flags every proximity spell, while annotators tag only clear engagement.

**Team pressing (distance model):**

| | Dec 2019 Barça (Valverde) | Dec 2019 Real Madrid | Mar 2020 Barça (Setién) | Mar 2020 Real Madrid |
|---|---:|---:|---:|---:|
| Pressures per out-of-possession minute | 11.6 | 11.5 | 12.1 | 11.5 |
| Counterpress within 5 s of a loss | **71%** | 58% | **67%** | 58% |
| Median time to first pressure after a loss | **0.75 s** | 1.10 s | **0.70 s** | 1.40 s |
| Mean pressing intensity (Bekkers) | 0.66 | 0.60 | 0.65 | 0.63 |
| Regain within 5 s of a pressure | 32% | 36% | 36% | 27% |

Barça's pressures started deeper: 44% in their own third, against 32% for Madrid, whose pressures concentrated in midfield (49%).

### 3b. Season 2020/21 under Koeman (events + 360)

| Per match, mean | Barça | Opponents |
|---|---:|---:|
| Pressures per opponent-possession minute | 4.9 | 4.0 |
| PPDA | **5.9** | 10.1 |
| Counterpress rate (pressure within 5 s of a loss) | 28% | 26% |
| Share of pressures in the attacking 40 yards | 26.5% | 18.2% |
| Regain within 5 s of a pressure | **30.5%** | 20.5% |

**Space given to the carrier (360, 36,151 opponent on-ball events).** The median distance from the carrier to the nearest Barça player is:
- 5.8 m in the opponent's build-up third.
- 4.5 m in midfield.
- 3.2 m in Barça's own third.

**Who presses.** Pressures per 90 (event-minute proxy, ≥450 min): Pedri 25.4, Ilaix Moriba 25.1, Busquets 19.0, Mingueza 14.9, Griezmann 14.4.

**Pressure-success model.**
- A GBM on 77,784 pressures with 360 context (292 matches) predicts a regain within 5 s.
- It scores AUC 0.67 and log loss 0.498, against 0.534 for the base rate.
- Barça regained after **27.2%** of their pressures against **23.2% expected**. Opponents managed 18.3% against 21.3% expected.

## 4. Limitations
- Only two matches of open tracking exist for Barça, and from 2019/20, one season before the xG test season. Broadcast tracking also misses off-screen players, so rates are normalised by visible out-of-possession time as well.
- The season-level pressing measures come from events and 360 snapshots, with no velocities.
- The pressure-success model is evaluated on events/360 pressures. It was not applied to tracking-derived pressures, because their features (duration, annotator-tagged counterpresses) are not defined the same way.
- Minutes per player are approximated from event timestamps.

## 5. Reproduce
See the README: `build_data.py → train_xg.py → train_extras.py → run_pressing.py → run_season_pressing.py`, then `pytest` (12 tests) and notebooks 01–08.

## References
- Andrienko, G. et al. (2017). Visual analysis of pressure in football. *Data Mining and Knowledge Discovery*.
- Anzer, G. & Bauer, P. (2021). A goal scoring probability model for shots based on synchronized positional and event data in football (soccer). *Frontiers in Sports and Active Living*.
- Bauer, P. & Anzer, G. (2021). Data-driven detection of counterpressing in professional football. *Data Mining and Knowledge Discovery*.
- Bekkers, J. (2025). Pressing Intensity: an intuitive measure for pressing in soccer. arXiv.
- Davis, J. & Robberechts, P. (2024). Biases in expected goals models confound finishing ability. arXiv.
- Decroos, T. et al. (2019). Actions speak louder than goals: valuing player actions in soccer. *KDD*.
- Kull, M., Silva Filho, T. & Flach, P. (2017). Beta calibration. *AISTATS*.
- Lucey, P. et al. (2015). Quality vs quantity: improved shot prediction in soccer using strategic features from spatiotemporal data. *MIT Sloan SAC*.
- Robberechts, P. & Davis, J. (2020). How data availability affects the ability to learn good xG models. *MLSA*.
- Spearman, W. et al. (2017). Physics-based modeling of pass probabilities in soccer. *MIT Sloan SAC*.
- Spearman, W. (2018). Beyond expected goals. *MIT Sloan SAC*.
- Van Roy, M., Cascioli, L. & Davis, J. (2023). ETSY: a rule-based approach to event and tracking data synchronization. *MLSA*.
- Wang, Z. et al. (2024). TacticAI: an AI assistant for football tactics. *Nature Communications*.
