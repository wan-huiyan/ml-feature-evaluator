"""The training-window proof: its committed output, and the claim it makes. Standard library only."""
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "proof"))
sys.dont_write_bytecode = True
import window_maturity as proof  # noqa: E402


class WindowProofTest(unittest.TestCase):
    def test_committed_output_is_what_the_script_prints(self):
        done = subprocess.run([sys.executable, str(ROOT / "proof/window_maturity.py")],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(done.stdout, (ROOT / "proof/window_output.txt").read_text())

    def test_the_table_lists_exactly_the_months_with_nothing_still_to_come(self):
        data = proof.simulate(seed=0)
        _, found = proof.run_skill_script()
        for name in proof.OUTPUTS:
            last, count = found[name]
            usable = [month for month in proof.MONTHS if month <= last]
            self.assertEqual(proof.complete_months(data, name), usable, name)
            self.assertEqual(len(usable), count, name)

    def test_the_plain_month_count_trains_on_wrong_labels(self):
        data = proof.simulate(seed=0)
        for name in proof.OUTPUTS:
            seen, true, missing = proof.rates(data, name, proof.MONTHS)
            self.assertGreater(missing, 0, name)
            self.assertLess(seen, true, name)


if __name__ == "__main__":
    unittest.main()
