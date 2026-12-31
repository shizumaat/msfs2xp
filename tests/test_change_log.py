"""data/changes.json, the change log XPAirportBuilder reads to tell which converted packs a newer converter would make better:
seqs in order and never reused, one known feature per entry, a short text, and the history maps (builds, apps) naming real seqs."""
import json
import unittest
from pathlib import Path

LOG = Path(__file__).resolve().parent.parent / "data" / "changes.json"
CHECKS = {"hidden_stains", "asphalt_heading"}          # the file tests the app knows (xpab_engine.conversions.CHECKS)


class TestChangeLog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.log = json.loads(LOG.read_text(encoding="utf-8"))

    def test_entries(self):
        changes, features = self.log["changes"], self.log["features"]
        self.assertEqual(self.log["format"], 1)
        self.assertEqual([c["seq"] for c in changes], list(range(1, len(changes) + 1)))      # appended in order, none reused
        for c in changes:
            self.assertLessEqual(set(c), {"seq", "commit", "feature", "text", "check", "maybe"}, c)
            self.assertIn(c["feature"], features, c)
            self.assertTrue(0 < len(c["text"]) <= 160 and c["text"].endswith("."), c)
            self.assertIn(c.get("check", "hidden_stains"), CHECKS, c)
            self.assertIn(c.get("maybe", True), (True, False), c)

    def test_history_names_real_seqs(self):
        seqs = {c["seq"] for c in self.log["changes"]}
        for commit, carried in self.log["builds"].items():
            self.assertRegex(commit, r"^[0-9a-f]{7}$")
            self.assertLessEqual(set(carried), seqs, commit)
            self.assertEqual(carried, sorted(carried), commit)
        for app, commit in self.log["apps"].items():
            self.assertRegex(app, r"^\d+\.\d+\.\d+$")
            self.assertIn(commit, self.log["builds"], app)            # every shipped converter can be placed


if __name__ == "__main__":
    unittest.main()
