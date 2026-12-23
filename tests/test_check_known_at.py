"""Tests for check_known_at.py. Standard library only: python3 -m unittest discover -s tests"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "plugins/ml-feature-evaluator/scripts/check_known_at.py"

PREDICTIONS = "entity_id,predicted_at\na,2024-03-01\nb,2024-03-01\n"


class GateTest(unittest.TestCase):
    def run_gate(self, values, predictions=PREDICTIONS, column="updated_at", extra=()):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for name, text in (("p.csv", predictions), ("v.csv", values)):
                path = Path(folder) / name
                if text is not None:
                    path.write_text(text, encoding="utf-8")
                paths.append(str(path))
            done = subprocess.run(
                [sys.executable, str(SCRIPT), "--predictions", paths[0], "--values", paths[1],
                 "--written-at", column, *extra],
                capture_output=True, text=True,
            )
        self.assertNotIn("Traceback", done.stderr)
        return done.returncode, done.stdout

    def test_values_written_before_pass(self):
        code, out = self.run_gate("entity_id,value,updated_at\na,1,2024-01-01\nb,2,2024-02-01\n")
        self.assertEqual(code, 0, out)

    def test_value_written_only_after_is_a_leak(self):
        code, out = self.run_gate("entity_id,value,updated_at\na,1,2024-01-01\nb,2,2024-05-01\n")
        self.assertEqual(code, 1, out)
        self.assertIn("1 of 2", out)

    def test_history_passes_and_says_to_use_the_as_of_value(self):
        code, out = self.run_gate(
            "entity_id,value,updated_at\na,1,2024-01-01\na,9,2024-05-01\nb,2,2024-02-01\n")
        self.assertEqual(code, 0, out)
        self.assertIn("not the latest", out)

    def test_entity_without_a_value_is_reported_not_failed(self):
        code, out = self.run_gate("entity_id,value,updated_at\na,1,2024-01-01\n")
        self.assertEqual(code, 0, out)
        self.assertIn("no stored value: 1", out)

    def test_creation_column_cannot_be_checked(self):
        rows = "entity_id,value,created_at\na,1,2024-01-01\nb,2,2024-02-01\n"
        self.assertEqual(self.run_gate(rows, column="created_at")[0], 2)
        self.assertEqual(self.run_gate(rows, column="created_at", extra=["--never-updated"])[0], 0)

    def test_times_on_the_prediction_day(self):
        predictions = "entity_id,predicted_at\na,2024-03-01T12:00:00\n"
        before = "entity_id,value,updated_at\na,1,2024-03-01T11:00:00\n"
        after = "entity_id,value,updated_at\na,1,2024-03-01T13:00:00\n"
        self.assertEqual(self.run_gate(before, predictions)[0], 0)
        self.assertEqual(self.run_gate(after, predictions)[0], 1)

    def test_same_day_without_a_time_cannot_be_checked(self):
        code, out = self.run_gate("entity_id,value,updated_at\na,1,2024-03-01\nb,2,2024-01-01\n")
        self.assertEqual(code, 2, out)

    def test_inputs_that_cannot_be_checked(self):
        good = "entity_id,value,updated_at\na,1,2024-01-01\n"
        cases = {
            "missing file": None,
            "empty file": "",
            "header only": "entity_id,value,updated_at\n",
            "no date": "entity_id,value,updated_at\na,1,\n",
            "not a date": "entity_id,value,updated_at\na,1,last week\n",
            "cut short, no newline": "entity_id,value,updated_at\na,1,2024-01-01\nb,2,2024-01-0",
            "short row": "entity_id,value,updated_at\na,1\n",
            "open quote": 'entity_id,value,updated_at\na,"1,2024-01-01\n',
            "no column": "entity_id,value\na,1\n",
            "written-at column twice": "entity_id,value,updated_at,updated_at\na,1,2024-05-01,2024-01-01\n",
            "only blank values": "entity_id,value,updated_at\na,,2024-01-01\nb, ,2024-01-01\n",
            "ids do not match": "entity_id,value,updated_at\nzz,1,2024-01-01\n",
            "mixed time zones": "entity_id,value,updated_at\na,1,2024-01-01T00:00:00Z\n",
        }
        for name, values in cases.items():
            with self.subTest(name):
                code, out = self.run_gate(values)
                self.assertEqual(code, 2, out)
                self.assertIn("COULD NOT CHECK", out)
        with self.subTest("empty predictions"):
            self.assertEqual(self.run_gate(good, predictions="entity_id,predicted_at\n")[0], 2)

    def test_a_date_cast_to_a_timestamp_has_no_time_of_day(self):
        written = "entity_id,value,updated_at\na,1,2024-03-01 00:00:00\n"
        for predicted in ("2024-03-01 12:00:00", "2024-03-01 00:00:00", "2024-03-01"):
            with self.subTest(predicted):
                code, out = self.run_gate(written, f"entity_id,predicted_at\na,{predicted}\n")
                self.assertEqual(code, 2, out)

    def test_a_blank_filled_in_after_the_prediction_is_a_leak(self):
        code, out = self.run_gate(
            "entity_id,value,updated_at\na,,2024-01-01\na,5,2024-05-01\nb,2,2024-02-01\n")
        self.assertEqual(code, 1, out)
        self.assertIn("1 of 2", out)

    def test_a_value_cleared_after_the_prediction_is_a_leak(self):
        code, out = self.run_gate("entity_id,value,updated_at\na,,2024-05-01\nb,2,2024-02-01\n")
        self.assertEqual(code, 1, out)

    def test_a_blank_written_before_counts_as_no_stored_value(self):
        code, out = self.run_gate("entity_id,value,updated_at\na,,2024-01-01\nb,2,2024-02-01\n")
        self.assertEqual(code, 0, out)
        self.assertIn("no stored value: 1", out)
        self.assertIn("1 of 2 predictions have a value", out)

    def test_inserted_at_is_a_creation_date(self):
        rows = "entity_id,value,inserted_at\na,1,2024-01-01\nb,2,2024-02-01\n"
        self.assertEqual(self.run_gate(rows, column="inserted_at")[0], 2)
        self.assertEqual(self.run_gate(rows, column="inserted_at", extra=["--never-updated"])[0], 0)

    def test_unusual_line_separator_inside_a_value(self):
        code, out = self.run_gate(
            "entity_id,value,updated_at\na,x\u2028y,2024-01-01\nb,2,2024-02-01\n")
        self.assertEqual(code, 0, out)

    def test_same_day_write_is_not_hidden_by_an_earlier_one(self):
        code, out = self.run_gate(
            "entity_id,value,updated_at\na,1,2024-01-01\na,9,2024-03-01\nb,2,2024-02-01\n")
        self.assertEqual(code, 2, out)

    def test_pass_says_how_many_predictions_had_no_value(self):
        code, out = self.run_gate("entity_id,value,updated_at\na,1,2024-01-01\n")
        self.assertEqual(code, 0, out)
        self.assertRegex(out, r"KNOWN.*1 of 2 predictions have a value")


if __name__ == "__main__":
    unittest.main()
