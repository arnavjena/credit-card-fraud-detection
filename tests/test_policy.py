import unittest
from score import batch
from fraud import FEATURES, features, select, evaluate, tune
import numpy as np
import pandas as pd
import joblib


class PolicyTests(unittest.TestCase):
    def test_ties_and_budget(self):
        s = np.array([0.9, 0.95, 0.9, 0.2])
        self.assertEqual(select(s, 0.9, 2).tolist(), [True, True, False, False])
        self.assertFalse(select(s, 0.1, 0).any())

    def test_loss_accounting(self):
        y = np.array([True, False, True])
        result = evaluate(y, np.array([100, 999, 10]), np.array([True, True, False]))
        self.assertEqual(result["cost"], 36)
        self.assertEqual(result["saving"], 74)

    def test_empty_queue(self):
        self.assertTrue(
            np.isinf(tune(np.zeros(1000, bool), np.ones(1000), np.arange(1000)))
        )

    def test_tuning(self):
        y = np.zeros(1000, bool)
        y[-2] = True
        self.assertEqual(tune(y, np.full(1000, 100), np.arange(1000)), 998)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            features(pd.DataFrame({"Amount": [3]}))

    def test_invalid_amount(self):
        for v in [-1, np.inf, np.nan]:
            x = pd.DataFrame(np.zeros((1, 29)), columns=FEATURES)
            x["Amount"] = v
            with self.assertRaises(ValueError):
                features(x)

    def test_model_and_leakage(self):
        x = pd.DataFrame(np.zeros((1000, 29)), columns=FEATURES)
        model = joblib.load("model.joblib")
        pred, m = batch(x, model)
        other, _ = batch(x.assign(Class=1, Time=100), model)
        pd.testing.assert_frame_equal(pred, other)
        self.assertTrue(pred.risk_score.between(0, 1).all())
        self.assertLessEqual(m["alerts"], 3)
