# Will It Grow? California wildfire escalation at discovery

Estimate the probability that a reported California wildfire reaches 300 acres. This retrospective study follows the submitted [STA 221 proposal](../Aviral_SinghChauhan_PavanKumar_Nuthi_Rithvik_Rahul_Vikhas_SomasundaramGiri.pdf) and [handoff](../HANDOFF.md). A training example is a reported fire. The target population therefore excludes locations and dates without a reported fire.

## Results from the completed run

Both models trained on 170,247 fires (2,079 events). Recalibration used 38,464 later fires (362 events). All 283,283 eligible records received complete seven-day weather features. Independent checks reproduced the January, inland and coastal ERC windows and sampled predictions from each reloaded model.

| Held-out years | Fires / large fires | Prevalence | LASSO average precision, fire records only → with weather | Boosting average precision, fire records only → with weather |
|---|---:|---:|---:|---:|
| 2016–2020 | 43,892 / 520 | 1.18% | 6.49% → 7.64% | 6.50% → 7.14% |
| 2021–2024 | 30,680 / 282 | 0.92% | 4.29% → 6.32% | 4.25% → 6.16% |

Weather improved observed average precision for both models in both periods. Weather-based LASSO achieved slightly higher average precision and boosting achieved higher ROC-AUC. The paired year-bootstrap intervals for the average-precision differences include zero in both periods. Among recent fires, the highest-risk tenth identified 53.2% of large fires with LASSO and 53.9% with boosting.

Both recalibrated weather models underpredicted the aggregate event rate. In 2016–2020 mean predictions were 0.83% (LASSO) and 0.84% (boosting), with 1.18% observed. In 2021–2024 they were 0.67% and 0.75%, with 0.92% observed. Consult the reliability curves for the differences across risk levels.

Location, prior local ignition count, vapor pressure deficit and relative humidity had some of the largest fitted numeric IQR effects. Daily and weekly vapor pressure deficit entered the LASSO with opposing signs. Read their effects as conditional associations among correlated predictors. See [numeric effect estimates](results/weather/iqr_effects.csv), [held-out metrics](results/weather/metrics.csv), and [paired comparison intervals](results/weather/boost_minus_lasso.csv).

## Implementation plan

| Stage | Deliverable | Verification |
|---|---|---|
| 1. Reproduce the California cohort | Checksum-verified national FPA FOD v7 database and one row per California fire | Reconcile counts, dates, IDs and coordinate exclusions. |
| 2. Build discovery-time predictors | Location, season, hour and missingness, agency, ownership, and earlier fire history | Use an explicit feature list and enforce strictly earlier dates for history. |
| 3. Join gridMET | California subsets for ten variables and seven complete days of weather per fire | Cross calendar-year boundaries, decode packed values, flag coastal replacements and reproduce example windows from raw files. |
| 4. Answer RQ1 and RQ2 | LASSO and histogram gradient boosting with and without weather | Use the same fires and forward-chaining folds in all comparisons. Save coefficients, IQR effects, tuning scores and model artifacts. |
| 5. Answer RQ3 | Raw and Platt-scaled probabilities evaluated in two later periods | Save reliability bins, annual drift, federal-only sensitivity, triage capture and paired year-bootstrap intervals. |

## Reproduce the analysis

Run these commands from this folder with Python 3.11 and curl. A complete run downloads 340 regional weather subsets. Network time varies. Each finished weather subset and annual join is reusable. Use a fresh processed-data directory if you change the feature definitions.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
sh src/download_fires.sh
python src/cohort.py
python src/weather_download.py
python src/weather_features.py
for dataset in fires weather; do
  python src/train.py "$dataset" &&
  python src/evaluate.py "$dataset" &&
  python src/figures.py "$dataset" &&
  python src/check_results.py "$dataset" || exit 1
done
```

The fire-record analysis can run as soon as the cohort is ready. Its results go under `results/fires/`. The full model goes under `results/weather/`. Each directory contains loadable scikit-learn pipelines, Platt calibrators, row-level probabilities, tuning records, metrics, coefficient and effect tables, and figures. A model artifact stores the input column names under `features`. Apply its `model.predict_proba(X)[:,1]` to prepared features, clip to [1e-12, 1−1e-12], take the logit, and pass the resulting single column to the saved calibrator to obtain recalibrated probabilities.

## Data and modeling decisions

- **Fire records.** Use the SQLite Fires table in [FPA FOD, 7th edition](https://doi.org/10.2737/RDS-2013-0009.7). The source contains 283,285 California fires and 3,243 events. Bounding-box filtering removes one small fire each in 2003 and 2019. The modeling cohort contains 283,283 fires.
- **Area history.** Use 0.1° cells. Count all strictly earlier ignitions. Estimate the historical large-fire fraction from outcomes with containment dates strictly earlier than the current discovery date. Use five pseudo-observations at a fixed 1% prior. The recency measure uses the discovery date of the most recent known large fire. Containment is a proxy for when final acreage became knowable. Its date is missing in 121,824 California reports, so the outcome-based history can underrepresent areas with incomplete records.
- **Weather.** The [gridMET archive](https://www.climatologylab.org/gridmet.html) supplies temperature, humidity, wind, precipitation, vapor pressure deficit, energy release component, and 100- and 1,000-hour dead fuel moisture. Request daily California bounding-box subsets through HTTPS NCSS. The 1991 subsets need only December 25–31. Take the nearest grid point, then the nearest land cell in grid-index distance if needed. Use the prior day, week mean, and week maximum or minimum according to variable. For precipitation, use the weekly total in place of the extreme. Save both precipitation summaries in the feature table. Use the total in modeling because the seven-day mean is exactly proportional to it.
- **Preprocessing.** Median imputation, numeric scaling and rare-level grouping (fewer than 50 training records) are fit within each fold. Include the discovery-time missingness indicator. Agency and ownership are treated as available at discovery. Cause, incident identifiers, the current fire’s final size and containment details are excluded from the predictors.
- **Tuning.** Train through 2000, 2003 and 2006 and validate on 2001–2003, 2004–2006 and 2007–2010, respectively. Choose the lowest mean fold log-loss. Tune LASSO strength and boosting leaf/iteration counts, then refit through 2010. Both models use the observed event proportions. LASSO uses the liblinear solver. Boosting uses fixed candidate iteration counts to preserve temporal validation.
- **Calibration and uncertainty.** Fit one Platt calibrator per model using only 2011–2015. Report 2016–2020 and 2021–2024 separately due to the reporting-system change. Average precision measures ranking against each period’s prevalence. Assess probability quality with log-loss, Brier score, reliability curves, and observed versus predicted yearly rates. RQ2 intervals use paired differences on the same 1,000 whole-year bootstrap resamples. Intervals condition on the fitted models, and the four-year second period supports descriptive uncertainty only.
- **Interpretation.** An IQR effect is the mean change in fitted probability when a numeric feature is increased by its training-set interquartile range over training observations with the other inputs fixed. These are model associations. Correlation, particularly among weather summaries, limits attribution to individual variables. The weather is retrospective and historical suppression practices influence recorded final acreage.

## Reading the outputs

| Question | Files within each result directory |
|---|---|
| Which predictors contribute? | `coefficients.csv`, `iqr_effects.csv`, `effects.png` |
| Which model ranks and scores fires better? | `metrics.csv`, `boost_minus_lasso.csv`, `intervals.csv`, `tuning.csv` |
| Are recent probabilities reliable? | `reliability.png`, `reliability.csv`, `yearly.png`, `yearly.csv`, `risk_maps.png`, `map_cells.csv` |
| How can I inspect individual predictions? | `predictions.parquet` keyed by FOD ID, with split, actual outcome, location and four probability columns |
| What data checks support the join? | `weather_spot_checks.csv` and `weather_by_split.csv` in the weather results |

Reliability bins are equal-frequency groups within each model, scope and test period. The yearly chart includes in-sample predictions through 2010 and calibration-fit years 2011–2015. The maps use 0.25° cells with at least 30 fires for display. The CSV retains cell counts and all occupied cells.

## Local fire history and elastic-net experiments

From the project directory, run `python src/history_experiments.py`, then `python src/compare_history.py`. These scripts use the saved weather cohort and original model artifacts. Results are in `results/history_elastic/`.

For the history comparison, the original cumulative-count predictions serve as the reference. Each refit uses the reference model’s hyperparameters and retains every other predictor, including prior large-fire share and recency. Within each 0.1° cell the alternative count covers the interval from five calendar years before discovery up to, and excluding, the discovery date. A second input measures coverage from the beginning of the archive, in years out of five. It measures calendar coverage and assumes the archive was observed continuously. Each variant gets its own Platt calibrator trained on the original calibration years.

For elastic net, the original cumulative-count feature set is held fixed. Three C values (0.01, 0.1, 1) and five L1 fractions (0, 0.25, 0.5, 0.75, 1) are compared using the original forward-year folds. The reported mixed-penalty model minimizes mean fold log-loss among the three interior fractions. The endpoints provide ridge and LASSO comparisons. Saved models use the estimator in `src/elastic_logit.py`; include `src` on the Python path when loading them.

`metrics.csv` includes raw and recalibrated scores by year and test period. `predictions.parquet` aligns all variants by fire ID. `paired_intervals.csv` reports candidate-minus-reference differences using 1,000 paired whole-year bootstrap draws. These exploratory comparisons use previously inspected test periods.

## Random forest and weather PCA

Run `python src/forest_pca.py forest`, `python src/forest_pca.py pca`, then `python src/compare_forest_pca.py` after the history experiments. The new models use the original cumulative history and the same cohort, forward validation folds, and calibration period as the original weather models. Outputs are in `results/forest_pca/`.

The forest uses 400 trees, each trained on a bootstrap sample of 25% of the fold's training fires to limit runtime. The grid compares minimum leaf sizes of 25, 100 and 250, with either the square root or log base two of the encoded feature count tried at each split. Weather PCA compares 3, 6 and 10 components, with scaling and PCA fitted inside each training fold. Location, season, history, weather-imputation flag and categorical variables bypass PCA. A separate full-weather ridge model controls for the choice of penalty. Both ridge analyses tune C over 0.01, 0.1 and 1. Selection minimizes mean forward-fold log-loss.

The component table gives the variance fraction and loading vector for each selected component. Metric tables include annual and pooled test results before and after Platt calibration. The comparison table uses recalibrated predictions and the interval table pairs models within the same 1,000 whole-year bootstrap resamples. Comparisons on the previously inspected test periods are exploratory.

## Code review guide

Follow one fire through the pipeline in this order:

| File | Responsibility | Check while reviewing |
|---|---|---|
| [cohort.py](src/cohort.py) | Build the label, time splits and local history | Same-day starts are excluded. Only earlier closed fires contribute final sizes to outcome history. |
| [weather_features.py](src/weather_features.py) | Join seven days of gridMET observations | The window ends the day before discovery, including across January 1. |
| [train.py](src/train.py) | Fit preprocessing, original models and recalibration | Fold training, final fitting and calibration use distinct year ranges. |
| [history_experiments.py](src/history_experiments.py) | Replace the cumulative local count and fit five-year boosting | Calendar coverage enters alongside the windowed count. |
| [risk_review.py](src/risk_review.py) | Join frozen probabilities to weather and agency, summarize calibration, and plot risk capture | Quartiles come from training fires. Ranking restarts in each test period. |

Run `python src/risk_review.py` from this folder to regenerate the [weather and capture figure](results/risk_review/weather_and_capture.png) and its underlying tables. Q1–Q4 use training-period quartiles of previous-day vapor pressure deficit. Q4 starts above 2.39 kPa. The capture curve ranks all fires within a test period; it is a retrospective measure, not a simulation of daily dispatch. Subgroup differences are descriptive and can reflect differences in geography, season or reporting.
