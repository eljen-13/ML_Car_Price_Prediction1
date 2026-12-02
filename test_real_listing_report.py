"""Offline tests for real-listing report generation."""

import tempfile
import unittest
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


if __name__ == "__main__":
    unittest.main()
