"""Validate the published benchmark tables without CUDA or third-party packages."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median
import unittest

ROOT = Path(__file__).resolve().parents[1] / "results"


def read(folder, name):
    with (ROOT / folder / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def config(row):
    return tuple(row[k] for k in ("mode", "g", "w", "b"))


class ResultsTest(unittest.TestCase):
    def test_counts_and_rates(self):
        total = 0
        for folder, count, n in (("pilot", 3, 100), ("main", 39, 5000), ("warm", 6, 5000)):
            rows = read(folder, "metrics.csv")
            self.assertEqual(len(rows), count)
            self.assertEqual(len({row["run"] for row in rows}), count)
            for row in rows:
                self.assertEqual(int(row["n"]), n)
                total += int(row["n"])
                self.assertAlmostEqual(float(row["ips"]), n / float(row["seconds"]), delta=.001)
                self.assertLess(float(row["first"]), float(row["last"]))
                self.assertLessEqual(float(row["last"]), float(row["seconds"]))
        self.assertEqual(total, 225300)

    def test_summary_statistics(self):
        for folder in ("pilot", "main", "warm"):
            groups = defaultdict(list)
            for row in read(folder, "metrics.csv"):
                groups[config(row)].append(row)
            summary = read(folder, "summary.csv")
            self.assertEqual(len(summary), len(groups))
            self.assertEqual(set(groups), {config(r) for r in summary})
            for row in summary:
                runs = groups[config(row)]
                self.assertEqual(len(runs), int(row["reps"]))
                self.assertEqual(len(runs), 1 if folder == "pilot" else 3)
                for field in ("seconds", "ips", "window_ips", "overlap_s", "store_mib"):
                    value = median(float(r[field]) for r in runs)
                    self.assertAlmostEqual(float(row[field]), value, delta=.00001)
                rates = [float(r["ips"]) for r in runs]
                self.assertAlmostEqual(float(row["ips_min"]), min(rates), delta=.00001)
                self.assertAlmostEqual(float(row["ips_max"]), max(rates), delta=.00001)

    def test_overlap_and_disagreements(self):
        for folder in ("main", "warm"):
            for row in read(folder, "metrics.csv"):
                if row["mode"] == "A1":
                    self.assertLessEqual(float(row["cpu_done"]), float(row["first"]))
                    self.assertEqual(float(row["overlap_s"]), 0)
                elif folder == "warm":
                    self.assertGreater(float(row["overlap_s"]), 0)
        audit = read("main", "audit.csv")
        self.assertEqual(len({row["sample_id"] for row in audit}), 12)
        self.assertEqual(sum(row["within_fp32_top2"] == "True" for row in audit), 11)


if __name__ == "__main__":
    unittest.main()
