"""Offline tests for real-listing report generation."""

import tempfile
import unittest
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import scrape_and_test_mockups as listing_report


class RealListingReportTests(unittest.TestCase):
    def test_existing_mockups_are_included_on_repeated_runs(self) -> None:
        car = {
            "brand": "Volkswagen",
            "model": "Passat",
            "year": 2017,
            "mileage_km": 120000,
            "source_url": (
                "https://www.automobile.tn/fr/occasion/"
                "volkswagen/passat/123456"
            ),
        }
        prediction = {
            "status": "SUCCESS",
            "actual_price_dt": 50000.0,
            "predicted_price_dt": 51000,
            "absolute_error_dt": 1000.0,
            "percentage_error": 2.0,
            "warnings": [],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            mockups_dir = root / "mockups"
            reports_dir = root / "reports"

            with (
                patch.object(listing_report, "MOCKUPS_DIR", mockups_dir),
                patch.object(listing_report, "REPORT_DIR", reports_dir),
                patch.object(
                    listing_report,
                    "test_car",
                    return_value=prediction,
                ) as test_car,
            ):
                first_run = listing_report.process_mockups([car])
                second_run = listing_report.process_mockups([car])

                self.assertEqual(first_run, second_run)
                test_car.assert_called_once_with(car)

                listing_report.generate_report(second_run)
                report = pd.read_csv(
                    reports_dir / "real_listing_predictions.csv"
                )
                self.assertEqual(len(report), 1)
                self.assertEqual(report.loc[0, "status"], "SUCCESS")
                self.assertEqual(
                    report.loc[0, "model_artifact_sha256"],
                    listing_report.load_model_card()["model_artifact_sha256"],
                )
                summary = json.loads(
                    (reports_dir / "real_listing_evaluation.json").read_text(
                        encoding="utf-8"
                    )
                )
                self.assertIn("Small supplementary sample", summary["sample_size_note"])
                self.assertIn("same source", summary["source_limitation_note"])

    def test_stale_mockup_is_repredicted_for_the_current_pipeline(self) -> None:
        car = {
            "brand": "Volkswagen",
            "model": "Passat",
            "year": 2017,
            "mileage_km": 120000,
            "source_url": "https://example.test/listing/123456",
        }
        current_hash = "a" * 64
        old_mockup = {
            "listing": car,
            "model_test": {
                "status": "SUCCESS",
                "predicted_price_dt": 40000,
                "model_artifact_sha256": "b" * 64,
            },
        }
        fresh_result = {
            "status": "SUCCESS",
            "actual_price_dt": 50000.0,
            "predicted_price_dt": 51000,
            "absolute_error_dt": 1000.0,
            "percentage_error": 2.0,
            "warnings": [],
        }

        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            mockups_dir = root / "mockups"
            mockups_dir.mkdir()
            mockup_path = mockups_dir / "car_123456.json"
            mockup_path.write_text(json.dumps(old_mockup), encoding="utf-8")

            with (
                patch.object(listing_report, "MOCKUPS_DIR", mockups_dir),
                patch.object(
                    listing_report,
                    "load_model_card",
                    return_value={"model_artifact_sha256": current_hash},
                ),
                patch.object(
                    listing_report,
                    "test_car",
                    return_value=fresh_result,
                ) as test_car,
            ):
                results = listing_report.process_mockups([car])

            test_car.assert_called_once_with(car)
            self.assertEqual(results[0]["predicted_price_dt"], 51000)
            self.assertEqual(results[0]["model_artifact_sha256"], current_hash)
            saved = json.loads(mockup_path.read_text(encoding="utf-8"))
            self.assertEqual(
                saved["model_test"]["model_artifact_sha256"], current_hash
            )

    def test_report_rejects_mixed_model_versions(self) -> None:
        rows = [
            {
                "model_artifact_sha256": "a" * 64,
                "status": "SUCCESS",
                "actual_price_dt": 50000.0,
                "predicted_price_dt": 51000,
                "absolute_error_dt": 1000.0,
                "percentage_error": 2.0,
            },
            {
                "model_artifact_sha256": "b" * 64,
                "status": "SUCCESS",
                "actual_price_dt": 60000.0,
                "predicted_price_dt": 61000,
                "absolute_error_dt": 1000.0,
                "percentage_error": 1.67,
            },
        ]

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.object(
                listing_report,
                "REPORT_DIR",
                Path(temporary_directory) / "reports",
            ):
                with self.assertRaisesRegex(ValueError, "different model artifacts"):
                    listing_report.generate_report(rows)

    def test_missing_training_dataset_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_path = Path(temporary_directory) / "missing.csv"
            with patch.object(
                listing_report,
                "TRAINING_DATA_PATH",
                missing_path,
            ):
                with self.assertRaises(FileNotFoundError):
                    listing_report.load_training_urls()

    def test_training_dataset_with_only_blank_urls_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            training_path = Path(temporary_directory) / "training.csv"
            pd.DataFrame({"source_url": ["", "   "]}).to_csv(
                training_path,
                index=False,
            )
            with patch.object(
                listing_report,
                "TRAINING_DATA_PATH",
                training_path,
            ):
                with self.assertRaisesRegex(ValueError, "no source URLs"):
                    listing_report.load_training_urls()

    def test_scraper_skips_urls_already_in_training(self) -> None:
        training_url = "https://www.automobile.tn/fr/occasion/car/123456"
        with tempfile.TemporaryDirectory() as temporary_directory:
            training_path = Path(temporary_directory) / "training.csv"
            pd.DataFrame({"source_url": [training_url]}).to_csv(
                training_path,
                index=False,
            )
            with (
                patch.object(
                    listing_report,
                    "TRAINING_DATA_PATH",
                    training_path,
                ),
                patch.object(
                    listing_report.scraper,
                    "scrape_links",
                    return_value=[training_url],
                ),
                patch.object(listing_report.scraper, "scrape_car") as scrape_car,
                patch.object(listing_report.time, "sleep"),
            ):
                self.assertEqual(listing_report.scrape_pages(1, 1), [])
                scrape_car.assert_not_called()


if __name__ == "__main__":
    unittest.main()
