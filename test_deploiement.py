"""Focused deployment checks; run after modelisation.py and evaluation.py."""

import json
import sys
import tempfile
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import deploiement
from deploiement import (
    CURRENT_YEAR,
    REQUIRED_FEATURES,
    load_model,
    load_model_card,
    normalize_car,
    predict_price,
)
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

    def test_empty_categorical_fields_are_rejected(self) -> None:
        for value in ("", "   "):
            with self.subTest(value=value):
                car = self.example.copy()
                car["fuel"] = value
                with self.assertRaisesRegex(ValueError, "fuel"):
                    normalize_car(car)

    def test_negative_mileage_is_rejected(self) -> None:
        car = self.example.copy()
        car["mileage_km"] = -1
        with self.assertRaisesRegex(ValueError, "négatif"):
            normalize_car(car)

    def test_non_positive_fiscal_power_is_rejected(self) -> None:
        for value in (0, -1):
            with self.subTest(value=value):
                car = self.example.copy()
                car["fiscal_power_cv"] = value
                with self.assertRaisesRegex(ValueError, "strictement positive"):
                    normalize_car(car)

    def test_invalid_year_is_rejected(self) -> None:
        for year in (1949, CURRENT_YEAR + 1, 2020.5):
            with self.subTest(year=year):
                car = self.example.copy()
                car["year"] = year
                with self.assertRaisesRegex(ValueError, "year"):
                    normalize_car(car)

    def test_nan_and_infinite_numeric_values_are_rejected(self) -> None:
        invalid_values = {
            "year": float("nan"),
            "mileage_km": float("inf"),
            "fiscal_power_cv": float("-inf"),
        }
        for feature, value in invalid_values.items():
            with self.subTest(feature=feature):
                car = self.example.copy()
                car[feature] = value
                with self.assertRaisesRegex(ValueError, feature):
                    normalize_car(car)

    def test_unseen_brand_returns_warning(self) -> None:
        car = self.example.copy()
        car["brand"] = "Marque Jamais Vue"
        result = predict_price(car)
        self.assertTrue(
            any("brand" in warning for warning in result["avertissements"])
        )

    def test_numeric_values_outside_training_ranges_warn(self) -> None:
        card = load_model_card()
        car = self.example.copy()
        car["year"] = 1950
        car["mileage_km"] = (
            card["numeric_feature_ranges"]["mileage_km"]["max"] + 1
        )
        car["fiscal_power_cv"] = (
            card["numeric_feature_ranges"]["fiscal_power_cv"]["max"] + 1
        )

        result = predict_price(car)
        warnings = " ".join(result["avertissements"])
        self.assertIn("year", warnings)
        self.assertIn("mileage_km", warnings)
        self.assertIn("fiscal_power_cv", warnings)

    def test_prediction_is_within_training_price_range(self) -> None:
        result = predict_price(self.example)
        self.assertGreaterEqual(result["prix_estime_dt"], self.price_range[0])
        self.assertLessEqual(result["prix_estime_dt"], self.price_range[1])

    def test_prediction_is_rounded_to_nearest_100_dt(self) -> None:
        result = predict_price(self.example)
        normalized = {
            feature: self.example[feature] for feature in REQUIRED_FEATURES
        }
        raw_prediction = float(
            load_model().predict(pd.DataFrame([normalized]))[0]
        )
        self.assertEqual(
            result["prix_estime_dt"],
            int(round(raw_prediction / 100) * 100),
        )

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

    def test_empty_json_argument_returns_an_error_instead_of_starting_prompt(self) -> None:
        with (
            patch.object(sys, "argv", ["deploiement.py", "--car", ""]),
            patch("deploiement.interactive_mode") as interactive_mode,
        ):
            self.assertEqual(deploiement.main(), 1)
            interactive_mode.assert_not_called()

    def test_model_card_pipeline_hash_mismatch_fails_clearly(self) -> None:
        card = load_model_card().copy()
        card["model_artifact_sha256"] = "0" * 64

        with tempfile.TemporaryDirectory() as temporary_directory:
            card_path = Path(temporary_directory) / "model_card.json"
            card_path.write_text(
                json.dumps(card),
                encoding="utf-8",
            )
            with patch("deploiement.MODEL_CARD_PATH", card_path):
                load_model_card.cache_clear()
                with self.assertRaisesRegex(RuntimeError, "ne correspond pas"):
                    load_model_card()
                load_model_card.cache_clear()

    def test_hash_is_checked_before_pipeline_deserialization(self) -> None:
        card = load_model_card().copy()
        card["model_artifact_sha256"] = "0" * 64

        with tempfile.TemporaryDirectory() as temporary_directory:
            card_path = Path(temporary_directory) / "model_card.json"
            card_path.write_text(json.dumps(card), encoding="utf-8")
            with (
                patch.object(deploiement, "MODEL_CARD_PATH", card_path),
                patch("deploiement.joblib.load") as joblib_load,
            ):
                load_model.cache_clear()
                load_model_card.cache_clear()
                try:
                    with self.assertRaisesRegex(RuntimeError, "ne correspond pas"):
                        load_model()
                    joblib_load.assert_not_called()
                finally:
                    load_model.cache_clear()
                    load_model_card.cache_clear()


if __name__ == "__main__":
    unittest.main()
