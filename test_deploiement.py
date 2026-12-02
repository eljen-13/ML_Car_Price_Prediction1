"""Focused deployment checks; run after modelisation.py and evaluation.py."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

from deploiement import predict_price
from modelisation import load_dataset, split_dataset


ROOT_DIR = Path(__file__).resolve().parent


class DeploymentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        df = load_dataset()
        X_train, _, _, _ = split_dataset(df)
        cls.example = X_train.iloc[0].to_dict()
        cls.price_range = (
            float(df.loc[X_train.index, "price_dt"].min()),
            float(df.loc[X_train.index, "price_dt"].max()),
        )

    def test_missing_field_has_clear_error(self) -> None:
        car = self.example.copy()
        del car["fuel"]
        with self.assertRaisesRegex(ValueError, "fuel"):
            predict_price(car)

    def test_unseen_brand_returns_warning(self) -> None:
        car = self.example.copy()
        car["brand"] = "Marque Jamais Vue"
        result = predict_price(car)
        self.assertTrue(
            any("brand" in warning for warning in result["avertissements"])
        )

    def test_prediction_is_within_training_price_range(self) -> None:
        result = predict_price(self.example)
        self.assertGreaterEqual(result["prix_estime_dt"], self.price_range[0])
        self.assertLessEqual(result["prix_estime_dt"], self.price_range[1])

    def test_prediction_is_rounded_to_nearest_100_dt(self) -> None:
        result = predict_price(self.example)
        self.assertEqual(result["prix_estime_dt"] % 100, 0)

    def test_fresh_process_reloads_same_prediction(self) -> None:
        expected = predict_price(self.example)
        payload = json.dumps(self.example, ensure_ascii=False)
        code = (
            "import json; "
            "from deploiement import predict_price; "
            f"print(json.dumps(predict_price(json.loads({payload!r})), "
            "ensure_ascii=False))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT_DIR,
            check=True,
            capture_output=True,
            text=True,
        )
        actual = json.loads(completed.stdout)
        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
