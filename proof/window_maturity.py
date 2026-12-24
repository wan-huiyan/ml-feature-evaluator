#!/usr/bin/env python3
"""Two outputs that mature at different speeds: the plain month count against the per-output table.

SYNTHETIC: every account, date and outcome is made up by this script.
  upgrade  happens, if at all, within 60 days of the target date
  cancel   happens, if at all, within 270 days of the target date

Target dates are the first of each month of 2025 and the data ends on 2025-12-31,
so a plain count says "12 months of training data". The script knows what will
happen to every account, including after the data ends, so it can say which months
are really complete and compare that with the skill's valid_months.py.

Run:  python3 proof/window_maturity.py > proof/window_output.txt
Standard library only.
"""
import random
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "plugins/ml-training-window-assessor/scripts/valid_months.py"
MONTHS = [date(2025, month, 1) for month in range(1, 13)]
DATA_THROUGH = date(2025, 12, 31)
OUTPUTS = {"upgrade": (60, 0.20), "cancel": (270, 0.15)}  # lookforward days, chance it ever happens
ACCOUNTS_PER_MONTH = 500


def simulate(seed):
    """For each output and month, the date each account's outcome happens (None: never)."""
    rng = random.Random(seed)
    data = {}
    for name, (lookforward, chance) in OUTPUTS.items():
        for month in MONTHS:
            data[name, month] = [
                month + timedelta(days=1 + int(rng.random() * lookforward)) if rng.random() < chance else None
                for _ in range(ACCOUNTS_PER_MONTH)
            ]
    return data


def counts(outcomes):
    """(outcomes that will happen, outcomes already visible on the day the data ends)."""
    true = sum(day is not None for day in outcomes)
    seen = sum(day is not None and day <= DATA_THROUGH for day in outcomes)
    return true, seen


def rates(data, name, months):
    true, seen = map(sum, zip(*(counts(data[name, month]) for month in months)))
    total = len(months) * ACCOUNTS_PER_MONTH
    return seen / total, true / total, true - seen


def complete_months(data, name):
    """Months in which no outcome is still to come. Found from the data, not from a formula."""
    return [month for month in MONTHS if rates(data, name, [month])[2] == 0]


def run_skill_script():
    command = [sys.executable, str(SCRIPT), "--start", str(MONTHS[0]), "--labels-from", str(MONTHS[0]),
               "--data-through", str(DATA_THROUGH)]
    for name, (lookforward, _) in OUTPUTS.items():
        command += ["--output", f"{name}={lookforward}"]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    found = {}
    for line in done.stdout.splitlines()[2:]:
        name, _, last, months = [cell.strip() for cell in line.strip("|").split("|")]
        found[name] = (date.fromisoformat(last), int(months))
    return done.stdout.strip(), found


def main():
    data = simulate(seed=0)
    table, found = run_skill_script()
    print("SYNTHETIC: every account, date and outcome is made up by this script")
    print(f"{ACCOUNTS_PER_MONTH} accounts per month, target dates {MONTHS[0]} to {MONTHS[-1]}, "
          f"data ends {DATA_THROUGH}")
    print(f"plain month count: {len(MONTHS)} months for every output")
    print()
    print("the skill's valid_months.py:")
    print(table)
    for name, (lookforward, _) in OUTPUTS.items():
        print()
        print(f"{name} (up to {lookforward} days), one month at a time")
        print("  target month  outcomes seen  outcomes that will happen  still missing")
        for month in MONTHS:
            true, seen = counts(data[name, month])
            print(f"  {month}  {seen:>13}  {true:>25}  {true - seen:>13}")
        print("  positive rate a model would be trained on, against the real one:")
        last, months = found[name]
        usable = [month for month in MONTHS if month <= last]
        for label, chosen in (("plain count", MONTHS), ("per-output table", usable)):
            seen, true, missing = rates(data, name, chosen)
            print(f"    {label:18}{len(chosen):>3} months: {seen:.3f} seen, {true:.3f} real, "
                  f"{missing} positives labelled as negatives")
        print(f"  months with nothing missing, found from the data: {len(complete_months(data, name))}; "
              f"valid_months.py says: {months}")

    seeds = 100
    agree = sum(
        all(complete_months(simulate(seed), name) == [m for m in MONTHS if m <= found[name][0]]
            for name in OUTPUTS)
        for seed in range(seeds)
    )
    print()
    print(f"with {seeds} different random seeds, the months with nothing missing matched the "
          f"table in {agree} of {seeds}")


if __name__ == "__main__":
    main()
