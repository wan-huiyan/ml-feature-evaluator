<h1 align="center"><img src="docs/readme/banner.svg" width="100%" alt="ML Feature Evaluator"/></h1>

<p align="center">
  <img src="docs/readme/how-it-works.svg" width="720" alt="A small film. A fox in glasses adds a field called review_level to a model and the score goes up from 0.838 to 0.913. The fox takes out a magnifier and puts each value on a timeline: 356 of 442 were written after the prediction. They turn red and the field is stamped LEAK. A second field, intake_score, was known in time and may go on to the next check."/>
  <br/><sub>The numbers are from <a href="#the-check-on-a-planted-leak-and-a-redundant-field">the run below</a>. The leak was planted on purpose.</sub>
</p>

<p align="center">
  <a href="https://github.com/wan-huiyan/ml-feature-evaluator/releases"><img src="https://img.shields.io/github/v/release/wan-huiyan/ml-feature-evaluator" alt="GitHub release"/></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/wan-huiyan/ml-feature-evaluator" alt="license"/></a>
  <a href="https://github.com/wan-huiyan/ml-feature-evaluator/commits"><img src="https://img.shields.io/github/last-commit/wan-huiyan/ml-feature-evaluator" alt="last commit"/></a>
  <a href="https://claude.com/claude-code"><img src="https://img.shields.io/badge/Claude_Code-skill-orange" alt="Claude Code skill"/></a>
</p>

> **Before you spend a week wiring a new field into your model, check one thing: was it known at prediction time?**

A [Claude Code](https://claude.com/claude-code) skill for data scientists adding a field to a tabular model. After that check, if you ask, it also
looks at whether the field is worth adding.

## The check, on a planted leak and a redundant field

Public data: the diabetes set bundled with scikit-learn (442 patients; does the disease progress more
than the median in the next year). **Synthetic:** three extra fields and every date are made up by the
script. `review_level` is created before the prediction and overwritten after the outcome (the leak).
`risk_index` is three of the public columns added up, plus noise (redundant). `intake_score` is written
once, before the prediction (honest).

| Field added to the 10 public ones | AUC alone | AUC with the 10 (without it: 0.838) | 1. Date check | 2. Gain test (Q8) | Result |
|---|---|---|---|---|---|
| `review_level`, as stored (leak) | 0.823 | 0.913 | **LEAK**: 356 of 442 values did not exist yet | +0.074, would pass | **turned down** at step 1 |
| `risk_index` (redundant) | 0.811 | 0.836 | **KNOWN** | -0.002, p = 0.25 | **turned down** at step 2 |
| `intake_score` (honest) | 0.728 | 0.876 | **KNOWN** | +0.038, p = 0.009 | **let through** |

Each step misses what the other catches. The gain alone says to add the leak. The date check passes the
redundant field, which looks good on its own. A check on `created_at` also passes the leak, because no
row was created late; the last-write date catches it, and `review_level` rebuilt as of the prediction
date scores 0.835, so the whole gain is gone.

With 20 different random seeds for the three made-up fields: the leak was turned down 20 of 20 times,
the redundant field 20 of 20, and **the honest field was let through 18 times and turned down twice**,
when its gain was too small to tell from chance on 442 rows.

Step 2 is Q8 in [`value-diagnostic.md`](plugins/ml-feature-evaluator/references/value-diagnostic.md)
(gain above 0.005 with p < 0.05), coded in the proof script with a t-test corrected for folds that
share rows. The skill's other value criteria were not run. This shows the steps work on traps that
were planted. It does not show how often your data has them. A separate test of Claude with
and without the skill, on a similar task, [came out as a tie](#with-and-without-the-skills).

Script: [`proof/planted_leak.py`](proof/planted_leak.py). Full output: [`proof/output.txt`](proof/output.txt).
Run it with `python3 proof/planted_leak.py` (needs scikit-learn and numpy).

<img src="docs/readme/tea-string.svg" width="100%" alt=""/>

## Install

In Claude Code, one command at a time:

```
/plugin marketplace add wan-huiyan/ml-feature-evaluator
```

```
/plugin install ml-feature-evaluator@wan-huiyan-ml-feature-evaluator
```

Or copy the skill folder:

```bash
git clone --depth 1 https://github.com/wan-huiyan/ml-feature-evaluator.git /tmp/ml-feature-evaluator
mkdir -p ~/.claude/skills && cp -R /tmp/ml-feature-evaluator/plugins/ml-feature-evaluator ~/.claude/skills/ml-feature-evaluator
```

For another skill in this repo, change the plugin name in the second command, or both
`ml-feature-evaluator` folder names in the `cp` line.

In Cursor (2.4 or later), copy the same folder to its skills directory, or use the skills CLI:

```bash
git clone --depth 1 https://github.com/wan-huiyan/ml-feature-evaluator.git /tmp/ml-feature-evaluator
mkdir -p ~/.cursor/skills && cp -R /tmp/ml-feature-evaluator/plugins/ml-feature-evaluator ~/.cursor/skills/ml-feature-evaluator
```

```bash
npx skills add wan-huiyan/ml-feature-evaluator --global
```

Outside Claude Code, replace `${CLAUDE_SKILL_DIR}` in the skill's commands with the skill folder.

## Four skills here

| Skill | Use it when |
|---|---|
| `ml-feature-evaluator` | you are about to add one field and need to know it does not leak, then whether it helps |
| `client-signal-triage` | you were handed a list of fields and need GO / DEFER / NO-GO for each |
| `ml-training-window-assessor` | you want to train on more history and need usable months per output |
| `ml-scoring-select-drift` | scoring fails with `KeyError: [...] not in index` right after a retrain |

**Training window, checked on made-up data.** Two outputs, one that takes up to 60 days to happen and
one up to 270, twelve monthly target dates, data ending 2025-12-31. A plain count says 12 months for
both. The skill's script says 11 and 4. On the slow output, training on all 12 months shows a positive
rate of 0.102 where the real one is 0.153 (302 positives labelled as negatives); on its 4 months the
two agree. No made-up outcome takes longer than its stated window, which real data may not respect.
Script: [`proof/window_maturity.py`](proof/window_maturity.py). Output:
[`proof/window_output.txt`](proof/window_output.txt).

<img src="docs/readme/tea-string.svg" width="100%" alt=""/>

## Using the date check

Ask "was `plan_tier` known at prediction time?" or "should we add `plan_tier` to the model?". The
skill asks for the prediction time and the date each value was written, then runs
[`check_known_at.py`](plugins/ml-feature-evaluator/scripts/check_known_at.py), which uses only the
standard library and only the dates:

```bash
python3 plugins/ml-feature-evaluator/scripts/check_known_at.py \
  --predictions predictions.csv --values values.csv --written-at updated_at
```

Exit 0 means every value was there in time, 1 means a leak, 2 means it could not check (no dates,
empty or cut-short files, or only a creation date). A pass is only as true as the date column you give it.

## If you also ask "is it worth adding?"

After a pass, the skill runs a value diagnostic
([`references/value-diagnostic.md`](plugins/ml-feature-evaluator/references/value-diagnostic.md)):
data quality, outcome gradient, coverage gaps, gain ratio, conditional mutual information,
incremental cross-validated AUC, SHAP interactions and permutation importance. A GO comes with an
implementation plan that a fresh agent must review.

<details>
<summary>Decision criteria and their sources</summary>

Thresholds in **bold** are grounded in published sources. Thresholds in *italic* are practitioner heuristics — adjust based on your domain, sample size, and cost of errors.

| Criterion | Threshold | Source |
|-----------|-----------|--------|
| Outcome gradient | *>3x spread* | Heuristic |
| Leakage ceiling | *<10x spread* | Heuristic; cf. [Kaufman et al. (2012)](https://dl.acm.org/doi/10.1145/2382577.2382579) |
| Coverage gaps | *>20%* | Heuristic |
| Entropy reduction | *>30%* | Heuristic |
| Gain ratio | *>0.3* | Rule of thumb; the measure is from [Quinlan (1993)](https://link.springer.com/book/10.1007/BF00993309) |
| Conditional MI | *>50% of unconditional MI* | Rule of thumb; the method is from [Brown et al. (2012)](https://jmlr.org/papers/v13/brown12a.html) |
| Incremental AUC | **p<0.05** (DeLong or bootstrap) | [DeLong et al. (1988)](https://pubmed.ncbi.nlm.nih.gov/3203132/); [Demler et al. (2012)](https://pmc.ncbi.nlm.nih.gov/articles/PMC3684152/) |
| Population per category | **20-300** per leaf/category | [LightGBM docs](https://lightgbm.readthedocs.io/en/latest/Parameters-Tuning.html); [van der Ploeg et al. (2014)](https://link.springer.com/article/10.1186/1471-2288-14-137) |
| PSI (drift check) | **<0.10 / 0.10-0.25 / >0.25** | [Siddiqi (2006)](https://www.wiley.com/en-us/Credit+Risk+Scorecards-p-9780471754510); sample-size dependent per [Yurdakul (2018)](https://scholarworks.wmich.edu/dissertations/3208/) |
| SHAP interaction strength | *>10% of main effect* | Heuristic; cf. [Muschalik et al. (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb3a9313405e2d4175a5a3cfcd49999b-Abstract-Datasets_and_Benchmarks_Track.html) |
| Permutation importance | *>2σ from zero across folds* | Heuristic; cf. [scikit-learn docs](https://scikit-learn.org/stable/modules/permutation_importance.html) |
| Temporal safety | **All guards pass** | [Kapoor & Narayanan (2023)](https://www.cell.com/patterns/fulltext/S2666-3899(23)00159-9) |

**Note:** All thresholds above are heuristic starting points, not universal cutoffs. Calibrate to your domain, data scale, and pipeline complexity. A 2x gradient may be transformative in a low-signal domain; a 5x gradient may be insufficient if integration cost is extreme.

</details>

<details>
<summary>What the value report looks like (illustration: the numbers are made up)</summary>

The example passes 6 criteria, fails 2 (coverage gap and gain ratio) and explains why it is still GO.
Source: [`docs/demo-diagnostic.html`](docs/demo-diagnostic.html).

![Illustration with made-up numbers: header and outcome gradient](docs/demo-diagnostic-1.png)
![Illustration with made-up numbers: coverage, gain ratio, conditional MI and AUC](docs/demo-diagnostic-2.png)
![Illustration with made-up numbers: decision table and temporal check](docs/demo-diagnostic-3.png)
</details>

<img src="docs/readme/tea-string.svg" width="100%" alt=""/>

## With and without the skills

Two tasks on invented data, three runs each, marked blind:

| Task | Model | With the skill | Without | Out of |
|---|---|---|---|---|
| Three candidate features: one leaks, one is redundant, one is honest (`ml-feature-evaluator`) | Opus 5.6 | 12.0 | 11.7 | 12 |
| | Sonnet 5.6 | 12.0 | 12.0 | 12 |
| Sort 15 client fields into use, wait and leave out (`client-signal-triage`) | Opus 5.6 | 20.0 | 20.0 | 20 |
| | Sonnet 5.6 | 20.0 | 20.0 | 20 |

**A tie.** A current model finds these traps without the skills. What the skill adds is
the script that checks every row, and the same questions asked every time. Neither was scored here.
[Tasks, answers and scores](proof/with-and-without/).

## Limitations

- **The date check trusts your dates.** A "last modified" column that a batch job rewrites will
  report leaks that are not there, and a column that is not updated on overwrite will hide real ones.
- **Dates cannot see a field that is the outcome in disguise** but was recorded in time.
- **Binary classification.** The value thresholds assume AUC. They are rules of thumb.
- **Generated SQL** should be read before it runs against production data.

<details>
<summary>Research Foundations</summary>

### Papers

| Source | Contribution |
|--------|-------------|
| [Brown et al. (JMLR 2012)](https://jmlr.org/papers/v13/brown12a.html) — Conditional Likelihood Maximisation | Q7: Joint Mutual Information for evaluating features conditioned on existing features |
| [Kaufman, Rosset & Perlich (KDD 2012)](https://dl.acm.org/doi/10.1145/2382577.2382579) — Leakage in Data Mining | Q2: Leakage plausibility ceiling — "suspiciously high signal" detection |
| [Quinlan (1993)](https://link.springer.com/book/10.1007/BF00993309) — C4.5 | Q6: Gain ratio normalization to penalize high-cardinality expansions |
| [Kapoor & Narayanan (Patterns 2023)](https://www.cell.com/patterns/fulltext/S2666-3899(23)00159-9) — Leakage and the Reproducibility Crisis | Temporal safety: proxy leakage and preprocessing leakage types |
| [Breck et al. (MLSys 2019)](https://proceedings.mlsys.org/paper_files/paper/2019/hash/928f1160e52192e3e0017fb63ab65391-Abstract.html) — Data Validation for ML (Google TFDV) | Q0: Data quality pre-check, monitoring spec schema contracts |
| [Sculley et al. (NeurIPS 2015)](https://papers.neurips.cc/paper/5656-hidden-technical-debt-in-machine-learning-systems.pdf) — Hidden Technical Debt in ML | Decision framework: CACE principle, pipeline complexity considerations |
| [Lundberg & Lee (NeurIPS 2017)](https://arxiv.org/abs/1705.07874) — SHAP | Q9: Shapley additive explanations and interaction values |
| [Muschalik et al. (NeurIPS 2024)](https://proceedings.neurips.cc/paper_files/paper/2024/hash/eb3a9313405e2d4175a5a3cfcd49999b-Abstract-Datasets_and_Benchmarks_Track.html) — shapiq | Q9: Any-order Shapley interaction computation |
| [Kraev et al. (arXiv 2024)](https://arxiv.org/abs/2410.06815) — shap-select | Q10: Lightweight feature selection via SHAP regression |

### Tools & Libraries

| Tool | Contribution |
|------|-------------|
| [mlxtend](https://github.com/rasbt/mlxtend) | Q8: Sequential feature selection with CV |
| [Evidently AI](https://github.com/evidentlyai/evidently) | Q0: Data quality profiling, drift detection |
| [boruta_py](https://github.com/scikit-learn-contrib/boruta_py) | Q8: Shadow feature statistical testing |
| [mrmr](https://github.com/smazzanti/mrmr) | Q7: Minimum Redundancy Maximum Relevance |
| [shap](https://github.com/shap/shap) | Q9: SHAP values + pairwise interaction detection |
| [shapiq](https://github.com/mmschlk/shapiq) | Q9: Any-order Shapley interaction computation |
| [lofo-importance](https://github.com/aerdem4/lofo-importance) | Q10: Leave-One-Feature-Out importance with CV |
| [NannyML](https://github.com/NannyML/nannyml) | Monitoring: Performance estimation without ground truth |
| [alibi-detect](https://github.com/SeldonIO/alibi-detect) | Monitoring: Drift detection (KS, MMD, Chi-squared) |
| [river](https://github.com/online-ml/river) | Monitoring: Online/streaming ML with drift detectors |

### Industry

| Source | Contribution |
|--------|-------------|
| [Uber — Model Excellence Scores (2024)](https://www.uber.com/blog/enhancing-the-quality-of-machine-learning-systems-at-scale/) | Monitoring spec: SLO-style feature health contracts |
| [Nubank — Train-Serve Skew Guide](https://building.nubank.com/dealing-with-train-serve-skew-in-real-time-ml-models-a-short-guide/) | Monitoring spec: feature freshness and cache staleness |

</details>

<img src="docs/readme/tea-string.svg" width="100%" alt=""/>

## Changes

See [CHANGELOG.md](CHANGELOG.md).

## Acknowledgements

Trigger accuracy and eval suite improved using [schliff](https://github.com/Zandereins/schliff) — an autonomous skill scoring and improvement framework.

## License

MIT
