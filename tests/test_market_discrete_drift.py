"""Guard against tied training quantiles erasing discrete feature drift."""
import unittest
import numpy as np
import pandas as pd

from market_validation import FEATURES, drift


class FirstColumn:
    def predict(self, x):
        return x.iloc[:, 0].to_numpy()


class TestDiscreteDrift(unittest.TestCase):
    def test_binary_reversal_is_detected_with_training_cuts(self):
        a = np.r_[np.zeros(180), np.ones(21)]
        train = pd.DataFrame({k: a for k in FEATURES})
        model = FirstColumn()
        self.assertTrue(drift(train, train, model)["pass"])
        result = drift(train, 1 - train, model)
        self.assertTrue(result["valid"])
        self.assertGreater(result["prediction_psi"], .5)
        self.assertFalse(result["pass"])

    def test_unavailable_is_not_zero(self):
        train = pd.DataFrame({k: np.ones(220) for k in FEATURES})
        for hold in [train.iloc[:199], train * np.nan, train + 1]:
            result = drift(train, hold, FirstColumn())
            self.assertFalse(result["pass"])
            self.assertFalse(result["valid"])
            self.assertIsNone(result["prediction_psi"])
