#!/usr/bin/env python3
"""Was each stored value of a field written by the time of the prediction?

Decides from dates only. It never looks at the values or the outcome.

    check_known_at.py --predictions predictions.csv --values values.csv \
        --written-at updated_at

predictions.csv  entity_id, predicted_at      (one row per prediction)
values.csv       entity_id, value, <written-at column>
                 One row per entity (a snapshot table) or one row per write
                 (a history table). The column must say when THAT value was
                 written: a last-modified date, not a creation date.
                 A blank value written before the prediction is not a value.

A time of exactly 00:00:00 is read as a date with no time of day.

Exit codes
    0  every entity with a value had one before its prediction time
    1  at least one entity has no value from before its prediction time,
       only a later one: the field leaks
    2  could not check (no dates, empty, malformed or cut-short input)
"""
import argparse
import csv
import io
import re
import sys
from datetime import datetime, time

KNOWN, LEAK, CANNOT_CHECK = 0, 1, 2


class CannotCheck(Exception):
    pass


def read_rows(path, needed):
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            text = handle.read()
    except (OSError, UnicodeDecodeError) as error:
        raise CannotCheck(f"cannot read {path}: {error}")
    if not text.strip():
        raise CannotCheck(f"{path} is empty")
    if not text.endswith(("\n", "\r")):
        raise CannotCheck(f"{path} does not end with a newline, so it may be cut short")
    try:
        table = list(csv.reader(io.StringIO(text, newline=""), strict=True))
    except csv.Error as error:
        raise CannotCheck(f"{path} is not valid CSV: {error}")
    header, body = table[0], [row for row in table[1:] if row]
    repeated = [name for name in needed if header.count(name) > 1]
    if repeated:
        raise CannotCheck(f"{path} has more than one column named {', '.join(repeated)}")
    missing = [name for name in needed if name not in header]
    if missing:
        raise CannotCheck(f"{path} has no column {', '.join(missing)}")
    if not body:
        raise CannotCheck(f"{path} has a header and no rows")
    for number, row in enumerate(body, start=2):
        if len(row) != len(header):
            raise CannotCheck(f"{path} row {number} has {len(row)} fields, expected {len(header)}")
    return [dict(zip(header, row)) for row in body]


def parse_time(text, where):
    """Return (datetime, has_time_of_day). A date cast to a timestamp reads 00:00:00: no time."""
    text = text.strip()
    if not text:
        raise CannotCheck(f"{where} has no date")
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return when, when.time() != time()
    except ValueError:
        raise CannotCheck(f"{where} is not an ISO date: {text!r}")


def check(predictions_path, values_path, written_at, never_updated=False):
    """Return (exit_code, lines to print)."""
    if re.search("creat|insert", written_at.lower()) and not never_updated:
        raise CannotCheck(
            f"'{written_at}' looks like a creation date. A row can be created before the "
            "prediction and overwritten after it. Pass the last-modified column, or "
            "--never-updated if these rows are only ever inserted."
        )
    predictions = read_rows(predictions_path, ["entity_id", "predicted_at"])
    values = read_rows(values_path, ["entity_id", "value", written_at])

    writes = {}
    for number, row in enumerate(values, start=2):
        when = parse_time(row[written_at], f"{values_path} row {number}")
        writes.setdefault(row["entity_id"], []).append((*when, not row["value"].strip()))

    used = late = no_record = same_day = rewritten = 0
    for number, row in enumerate(predictions, start=2):
        predicted, predicted_has_time = parse_time(
            row["predicted_at"], f"{predictions_path} row {number}"
        )
        if row["entity_id"] not in writes:
            no_record += 1
            continue
        earlier = unclear = later = False
        for when, has_time, blank in writes[row["entity_id"]]:
            if (when.tzinfo is None) != (predicted.tzinfo is None):
                raise CannotCheck("some dates carry a time zone and some do not")
            if when.date() == predicted.date() and not (has_time and predicted_has_time):
                unclear = True
            elif when <= predicted:
                earlier = earlier or not blank
            else:
                later = True
        if unclear:  # an as-of join by date could pick up this same-day value
            same_day += 1
        elif earlier:
            used += 1
            rewritten += later
        elif later:  # a blank written late counts too: a cleared field can give the outcome away
            late += 1
        else:
            no_record += 1

    total = len(predictions)
    lines = [
        f"predictions: {total}",
        f"value written before the prediction: {used}",
        f"value written only after the prediction: {late}",
        f"written on the prediction day, time unknown: {same_day}",
        f"no stored value: {no_record}",
    ]
    if late:
        lines.append(
            f"LEAK: for {late} of {total} predictions the stored value did not exist yet. "
            "Do not train on it. Rebuild it from a change history as of the prediction time."
        )
        return LEAK, lines
    if same_day:
        lines.append("COULD NOT CHECK: add the time of day to both date columns (00:00:00 is read as no time).")
        return CANNOT_CHECK, lines
    if not used:
        lines.append("COULD NOT CHECK: no prediction has a stored value. Do the ids match?")
        return CANNOT_CHECK, lines
    if rewritten:
        lines.append(
            f"{rewritten} of them were written again later. Train on the value as of the "
            "prediction time, not the latest one."
        )
    lines.append(
        f"KNOWN: {used} of {total} predictions have a value, and each was written before its "
        f"prediction. This is only as true as '{written_at}' is."
    )
    return KNOWN, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--values", required=True)
    parser.add_argument("--written-at", required=True, help="column saying when the value was written")
    parser.add_argument("--never-updated", action="store_true",
                        help="rows are only inserted, so a creation date is the write date")
    args = parser.parse_args(argv)
    try:
        code, lines = check(args.predictions, args.values, args.written_at, args.never_updated)
    except CannotCheck as error:
        code, lines = CANNOT_CHECK, [f"COULD NOT CHECK: {error}"]
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
