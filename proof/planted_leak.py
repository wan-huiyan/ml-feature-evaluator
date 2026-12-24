#!/usr/bin/env python3
"""Plant a leaky field and a redundant one in a public dataset and see what turns them down.

Public data: the diabetes set bundled with scikit-learn (442 patients, baseline
measurements, disease progression one year later; Efron et al., "Least Angle
Regression", 2004). It is loaded at run time and not copied into this repo.

SYNTHETIC: all three added fields and every date below are made up by this script.
  review_level   row created at baseline, then overwritten after the one-year
                 outcome for most patients (the upsert trap). This is the leak.
  risk_index     bmi + bp + s5 (equal weights, not fitted) plus noise, written once
                 at baseline. Looks good alone, adds nothing to those columns.
  intake_score   written once at baseline. A clean, useful control.

The last section runs the skill's gate on all three: the date check
(check_known_at.py), then, for a field that passes, Q8 of value-diagnostic.md
(cross-validated AUC gain above 0.005 with p < 0.05). The other criteria in that
file (Q0 to Q7, Q9, Q10) are not run here.

Run:  python3 proof/planted_leak.py > proof/output.txt
"""
import csv
import subprocess
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import sklearn
from scipy import stats
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

GATE = Path(__file__).resolve().parents[1] / "plugins/ml-feature-evaluator/scripts/check_known_at.py"
PLANT_SEEDS = range(20)


def fold_aucs(X, y):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
    return cross_val_score(model, X, y, cv=folds, scoring="roc_auc")


def auc(X, y):
    return fold_aucs(X, y).mean()


def plant(y, seed):
    """Return the change history of the two synthetic fields, and the prediction dates."""
    rng = np.random.default_rng(seed)
    predicted, review_history, intake_history = [], [], []
    for i, outcome in enumerate(y):
        baseline = date(2020, 1, 1) + timedelta(days=int(rng.integers(0, 365)))
        predicted.append((i, baseline))
        created = baseline - timedelta(days=30)
        first_value = float(rng.normal())  # set at intake, unrelated to the outcome
        review_history.append((i, first_value, created, created))
        if rng.random() < 0.8:  # most patients get a review after the outcome
            reviewed = baseline + timedelta(days=365 + int(rng.integers(1, 60)))
            review_history.append((i, float(2.0 * outcome + rng.normal()), created, reviewed))
        score = float(0.8 * outcome + rng.normal())
        written = baseline - timedelta(days=1)
        intake_history.append((i, score, written, written))
    return predicted, review_history, intake_history


def redundant_index(X, names, predicted, seed):
    """SYNTHETIC history of a field that repeats three columns the model already has.

    It has its own random generator, so adding it does not change the other two plants.
    """
    rng = np.random.default_rng([seed, 1])
    mix = sum(X[:, names.index(name)] for name in ("bmi", "bp", "s5"))
    values = mix + rng.normal(scale=0.25 * mix.std(), size=len(mix))
    day = timedelta(days=1)
    return [(i, float(values[i]), baseline - day, baseline - day) for i, baseline in predicted]


def q8(X, column, y):
    """Q8 of value-diagnostic.md: cross-validated AUC with and without the field.

    p is from the corrected resampled t-test (Nadeau and Bengio, 2003). The 25
    folds share patients, so a plain paired t-test would claim too much.
    """
    gain = fold_aucs(np.column_stack([X, column]), y) - fold_aucs(X, y)
    spread = np.sqrt((1 / len(gain) + 1 / 4) * gain.var(ddof=1))  # test/train size is 1/4
    p = 2 * stats.t.sf(abs(gain.mean()) / spread, len(gain) - 1) if spread > 0 else 1.0
    if gain.mean() > 0.005 and p < 0.05:
        return gain.mean(), p, "GO"
    if gain.mean() >= 0.001 and p < 0.05:
        return gain.mean(), p, "MARGINAL"
    return gain.mean(), p, "NO-GO"


def whole_gate(folder, X, y, predicted, history):
    """The date check first. Only a field that passes it goes on to Q8."""
    stored = snapshot(history)
    code, _ = gate(folder, predicted, stored, "updated_at")
    column = np.array([row[1] for row in stored])
    gain, p, value_verdict = q8(X, column, y)
    if code != 0:
        verdict = "NO-GO at the date check" if code == 1 else "COULD NOT CHECK"
    else:
        verdict = value_verdict + (" at Q8" if value_verdict != "GO" else "")
    return code, column, gain, p, value_verdict, verdict


def latest(history, not_after=None):
    """Latest value per patient, optionally as of each patient's own date."""
    out = {}
    for i, value, _, written in sorted(history, key=lambda row: row[3]):
        if not_after is None or written <= not_after[i]:
            out[i] = value
    return np.array([out[i] for i in range(len(out))])


def write_csv(path, header, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def gate(folder, predicted, rows, column):
    write_csv(folder / "predictions.csv", ["entity_id", "predicted_at"], predicted)
    write_csv(folder / "values.csv", ["entity_id", "value", "created_at", "updated_at"], rows)
    command = [sys.executable, str(GATE), "--predictions", str(folder / "predictions.csv"),
               "--values", str(folder / "values.csv"), "--written-at", column]
    done = subprocess.run(command, capture_output=True, text=True)
    return done.returncode, done.stdout.strip()


def snapshot(history):
    """What an upsert table keeps: one row per patient, the latest write."""
    rows = {}
    for row in sorted(history, key=lambda row: row[3]):
        rows[row[0]] = row
    return [rows[i] for i in range(len(rows))]


def main():
    data = load_diabetes()
    X = data.data
    y = (data.target > np.median(data.target)).astype(int)
    base = auc(X, y)

    predicted, review, intake = plant(y, seed=0)
    dates = dict(predicted)
    review_now, intake_now = snapshot(review), snapshot(intake)

    print(f"scikit-learn {sklearn.__version__}, numpy {np.__version__}")
    print(f"patients: {len(y)}, share with high progression: {y.mean():.3f}")
    print("model: logistic regression, AUC averaged over 5-fold cross-validation repeated 5 times")
    print("SYNTHETIC: review_level, risk_index, intake_score and all dates are made up by this script")
    print()
    print(f"baseline AUC (10 public features): {base:.3f}")
    for name, rows in (("review_level (planted leak)", review_now), ("intake_score (clean)", intake_now)):
        values = np.array([row[1] for row in rows])
        with_field = auc(np.column_stack([X, values]), y)
        print(f"  + {name}: {with_field:.3f}  gain {with_field - base:+.3f}")
    as_of = latest(review, not_after=dates)
    with_as_of = auc(np.column_stack([X, as_of]), y)
    print(f"  + review_level rebuilt as of the prediction date: {with_as_of:.3f}  gain {with_as_of - base:+.3f}")
    print()

    naive = sum(row[2] > dates[row[0]] for row in review_now)
    print(f"naive check, created_at after the prediction date: {naive} of {len(y)} rows -> passes the leak")
    print()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for title, rows, column in (
            ("review_level, snapshot table, by created_at", review_now, "created_at"),
            ("review_level, snapshot table, by updated_at", review_now, "updated_at"),
            ("intake_score, snapshot table, by updated_at", intake_now, "updated_at"),
            ("review_level, full change history, by updated_at", review, "updated_at"),
        ):
            code, out = gate(folder, predicted, rows, column)
            print(f"gate on {title}: exit {code}")
            print("\n".join("    " + line for line in out.splitlines()))
    print()

    gains = {"leak": [], "clean": [], "as-of": []}
    for seed in PLANT_SEEDS:
        predicted, review, intake = plant(y, seed)
        dates = dict(predicted)
        for key, values in (
            ("leak", np.array([row[1] for row in snapshot(review)])),
            ("clean", np.array([row[1] for row in snapshot(intake)])),
            ("as-of", latest(review, not_after=dates)),
        ):
            gains[key].append(auc(np.column_stack([X, values]), y) - base)
    print(f"the same plant with {len(PLANT_SEEDS)} different random seeds, AUC gain (lowest to highest):")
    for key, found in gains.items():
        print(f"  {key}: {min(found):+.3f} to {max(found):+.3f}")
    print()
    whole_gate_section(X, y, list(data.feature_names))


def fields(X, names, y, seed):
    predicted, review, intake = plant(y, seed)
    return predicted, (
        ("review_level (leaky)", review),
        ("risk_index (redundant)", redundant_index(X, names, predicted, seed)),
        ("intake_score (honest)", intake),
    )


def whole_gate_section(X, y, names):
    print("THE GATE ON THREE FIELDS: date check, then Q8 (gain above 0.005 with p < 0.05)")
    print("Q8 is also shown for a field the date check stops, to show what it would have said")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        predicted, three = fields(X, names, y, seed=0)
        print(f"{'field':24}{'AUC alone':>10}{'with field':>12}{'date check':>12}{'Q8 gain':>9}{'p':>9}  {'Q8 alone':9}gate")
        for title, history in three:
            code, column, gain, p, alone, verdict = whole_gate(folder, X, y, predicted, history)
            date_says = {0: "KNOWN", 1: "LEAK"}.get(code, "UNCHECKED")
            p_text = "<0.0001" if p < 0.0001 else f"{p:.4f}"
            print(f"{title:24}{auc(column.reshape(-1, 1), y):>10.3f}"
                  f"{auc(np.column_stack([X, column]), y):>12.3f}{date_says:>12}{gain:>+9.3f}"
                  f"{p_text:>9}  {alone:9}{verdict}")

        seen = {}
        for seed in PLANT_SEEDS:
            predicted, three = fields(X, names, y, seed)
            for title, history in three:
                *_, gain, _, _, verdict = whole_gate(folder, X, y, predicted, history)
                seen.setdefault(title, []).append((gain, verdict))
    print()
    print(f"the same three fields with {len(PLANT_SEEDS)} different random seeds:")
    for title, found in seen.items():
        verdicts = [verdict for _, verdict in found]
        counts = ", ".join(f"{verdict}: {verdicts.count(verdict)}" for verdict in sorted(set(verdicts)))
        low, high = min(g for g, _ in found), max(g for g, _ in found)
        print(f"  {title:24}{counts} of {len(found)}; Q8 gain {low:+.3f} to {high:+.3f}")


if __name__ == "__main__":
    main()
