import unittest
from model import train, classify

class SpamTests(unittest.TestCase):
    def test_model(self):
        model, report, matrix = train()
        self.assertEqual(matrix.sum(), 60)
        self.assertGreater(report["spam"]["f1-score"], .6)
        label, scores = classify(model, "Claim your free prize now")
        self.assertIn(label, ["legitimate", "spam"])
        self.assertAlmostEqual(sum(scores.values()), 1)
    def test_empty(self):
        model, _, _ = train()
        with self.assertRaises(ValueError):
            classify(model, " ")

if __name__ == "__main__":
    unittest.main()
