import unittest
from evaluation.replay import replay, summarize


class TestEvidence(unittest.TestCase):
    def test_main(self):
        self.assertEqual(replay("parrot")["FlowAgent"], {"EA": 71.50, "PV": 89.16})
        self.assertEqual(replay("dabench")["FlowAgent"], {"ABQ": 45.91, "PASQ": 49.51, "UASQ": 49.34})
        self.assertEqual(replay("statqa")["FlowAgent+K+S"]["joint"], 48.50)

    def test_duplicate_rejected(self):
        row = {"method": "A", "task": "test", "EA": "1", "PV": "1"}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            summarize("parrot", [row, row])
