
"""
Scrape fresh automobile.tn listings starting at page 110,
save each car as an individual JSON mockup, and test the
existing trained model against the real advertised prices.

Does NOT retrain or modify the model.
"""

import argparse
import json
import re
import time
import hashlib
from pathlib import Path
from datetime import datetime

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Reuse the existing scraper functions.
import main as scraper

# Reuse the existing deployment/prediction functions.
from deploiement import load_model_card, predict_price, REQUIRED_FEATURES


ROOT_DIR = Path(__file__).resolve().parent
MOCKUPS_DIR = ROOT_DIR / "mockups"
REPORT_DIR = ROOT_DIR / "reports"

TRAINING_DATA_PATH = ROOT_DIR / "data" / "dataset_voitures_tunisie.csv"


def load_training_urls():
    """Load previously scraped URLs to avoid testing on known listings."""

    if not TRAINING_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAINING_DATA_PATH}"
        )

    df = pd.read_csv(TRAINING_DATA_PATH)

    if "source_url" not in df.columns:
        raise ValueError(
            "Training dataset does not contain a 'source_url' column."
        )

    urls = {
        url.strip()
        for url in df["source_url"].dropna().astype(str)
        if url.strip()
    }

    if not urls:
        raise ValueError(
            "Training dataset contains no source URLs; "
            "cannot verify listing independence."
        )

    return urls


def create_filename(car):
    """Generate a safe, unique JSON filename for a listing."""

    url = car.get("source_url", "")
    listing_id = url.rstrip("/").split("/")[-1]

    if not listing_id.isdigit():
        listing_id = hashlib.md5(url.encode()).hexdigest()[:12]

    return f"car_{listing_id}.json"


def save_json(car, destination):
    """Save one listing as an individual JSON file."""

    destination.parent.mkdir(parents=True, exist_ok=True)

    with destination.open("w", encoding="utf-8") as file:
        json.dump(car, file, ensure_ascii=False, indent=4)


def scrape_pages(start_page, end_page, max_cars=None):
    """
    Scrape listings from a selected page range.

    Example: start_page=110, end_page=119
    """

    print("\n========== SCRAPING STARTED ==========")
    print(f"Pages: {start_page} to {end_page}")

    training_urls = load_training_urls()
    seen_urls = set(training_urls)

    all_cars = []

    for page_number in range(start_page, end_page + 1):

        page_url = (
            f"{scraper.BASE_URL}/fr/occasion/{page_number}"
        )

        print(f"\nReading page {page_number}: {page_url}")

        try:
            links = scraper.scrape_links([page_url])

        except Exception as error:
            print(f"Page error: {error}")
            continue

        print(f"Listings found: {len(links)}")

        for link in links:

            if link in seen_urls:
                print("Skipping previously collected listing:", link)
                continue

            seen_urls.add(link)

            if max_cars and len(all_cars) >= max_cars:
                return all_cars

            car = scraper.scrape_car(link)

            if car is None:
                continue

            # Keep even incomplete listings for inspection.
            car["scraped_page"] = page_number
            car["scraped_at"] = datetime.now().isoformat()

            all_cars.append(car)

            time.sleep(1.5)

        # Small delay between listing pages.
        time.sleep(1)

    return all_cars


def test_car(car):
    """Predict a listing's price and compare it with its real price."""

    actual_price = car.get("price_dt")

    if actual_price is None or pd.isna(actual_price):
        return {
            "status": "SKIPPED",
            "reason": "Missing advertised price"
        }

    missing = [
        field for field in REQUIRED_FEATURES
        if car.get(field) is None or pd.isna(car.get(field))
    ]

    if missing:
        return {
            "status": "SKIPPED",
            "reason": f"Missing features: {', '.join(missing)}"
        }

    try:
        result = predict_price(car)

        predicted_price = result["prix_estime_dt"]
        actual_price = float(actual_price)

        absolute_error = abs(actual_price - predicted_price)

        percentage_error = (
            absolute_error / actual_price * 100
            if actual_price > 0 else None
        )

        return {
            "status": "SUCCESS",
            "actual_price_dt": actual_price,
            "predicted_price_dt": predicted_price,
            "absolute_error_dt": round(absolute_error, 2),
            "percentage_error": (
                round(percentage_error, 2)
                if percentage_error is not None else None
            ),
            "typical_cv_mae_dt": result["erreur_typique_dt"],
            "warnings": result["avertissements"]
        }

    except Exception as error:
        return {
            "status": "ERROR",
            "reason": str(error)
        }


def process_mockups(cars):
    """Save individual JSON files and test each listing."""

    print("\n========== MODEL TESTING ==========")

    model_hash = load_model_card()["model_artifact_sha256"]
    MOCKUPS_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for index, car in enumerate(cars, start=1):

        filename = create_filename(car)
        json_path = MOCKUPS_DIR / filename

        if json_path.exists():
            with json_path.open("r", encoding="utf-8") as file:
                mockup = json.load(file)

            if (
                not isinstance(mockup, dict)
                or not isinstance(mockup.get("listing"), dict)
                or not isinstance(mockup.get("model_test"), dict)
            ):
                raise ValueError(
                    f"Existing mockup has an invalid structure: {json_path}"
                )

            if (
                mockup["listing"].get("source_url")
                != car.get("source_url")
            ):
                raise ValueError(
                    f"Existing mockup URL does not match listing: {json_path}"
                )

            print(f"Loading existing mockup: {filename}")
            car = mockup["listing"]
            test_result = mockup["model_test"]

            if test_result.get("model_artifact_sha256") != model_hash:
                print(
                    f"Recalculating cached prediction with current model: {filename}"
                )
                test_result = test_car(car)
                test_result["model_artifact_sha256"] = model_hash
                save_json(
                    {"listing": car, "model_test": test_result},
                    json_path,
                )

        else:
            test_result = test_car(car)
            test_result["model_artifact_sha256"] = model_hash

            mockup = {
                "listing": car,
                "model_test": test_result
            }

            save_json(mockup, json_path)

        row = report_row(filename, car, test_result)

        results.append(row)

        print(
            f"[{index}/{len(cars)}] "
            f"{car.get('brand')} {car.get('model')} "
            f"-> {test_result['status']}"
        )

        if test_result["status"] == "SUCCESS":
            print(
                f"Actual: {test_result['actual_price_dt']:,.0f} DT | "
                f"Predicted: {test_result['predicted_price_dt']:,.0f} DT | "
                f"Error: {test_result['absolute_error_dt']:,.0f} DT"
            )

    return results


def report_row(filename, car, test_result):
    """Convert a saved listing result to one report row."""

    return {
        "filename": filename,
        "source_url": car.get("source_url"),
        "brand": car.get("brand"),
        "model": car.get("model"),
        "year": car.get("year"),
        "mileage_km": car.get("mileage_km"),
        "actual_price_dt": test_result.get("actual_price_dt"),
        "predicted_price_dt": test_result.get("predicted_price_dt"),
        "absolute_error_dt": test_result.get("absolute_error_dt"),
        "percentage_error": test_result.get("percentage_error"),
        "model_artifact_sha256": test_result.get("model_artifact_sha256"),
        "status": test_result["status"],
        "reason": test_result.get("reason"),
        "warnings": " | ".join(test_result.get("warnings", []))
    }


def generate_report(results):
    """Generate CSV and JSON reports with aggregate evaluation metrics."""

    if not results:
        raise ValueError("No listing results are available for the report.")

    model_hashes = {
        row.get("model_artifact_sha256")
        for row in results
    }
    if len(model_hashes) != 1:
        raise ValueError(
            "Cannot combine real-listing results from different model artifacts."
        )
    model_hash = next(iter(model_hashes))
    if (
        not isinstance(model_hash, str)
        or len(model_hash) != 64
        or any(character not in "0123456789abcdef" for character in model_hash)
    ):
        raise ValueError(
            "Real-listing results must identify their model artifact by SHA-256."
        )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.DataFrame(results)

    csv_path = REPORT_DIR / "real_listing_predictions.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    successful = df[df["status"] == "SUCCESS"].copy()

    if successful.empty:
        print("\nNo successful predictions to evaluate.")
        return

    actual = successful["actual_price_dt"]
    predicted = successful["predicted_price_dt"]

    mae = mean_absolute_error(actual, predicted)
    rmse = mean_squared_error(actual, predicted) ** 0.5

    r2 = (
        r2_score(actual, predicted)
        if len(successful) >= 2 else None
    )

    report = {
        "evaluation_date": datetime.now().isoformat(),
        "report_scope": "supplementary_demonstration_not_holdout",
        "model_artifact_sha256": model_hash,
        "total_listings": int(len(df)),
        "successful_predictions": int(len(successful)),
        "skipped_or_failed": int(len(df) - len(successful)),
        "mae_dt": round(float(mae), 2),
        "rmse_dt": round(float(rmse), 2),
        "r2": round(float(r2), 4) if r2 is not None else None,
        "mean_percentage_error": round(
            float(successful["percentage_error"].mean()), 2
        ),
        "median_absolute_error_dt": round(
            float(successful["absolute_error_dt"].median()), 2
        ),
        "best_prediction_error_dt": round(
            float(successful["absolute_error_dt"].min()), 2
        ),
        "worst_prediction_error_dt": round(
            float(successful["absolute_error_dt"].max()), 2
        ),
        "sample_size_note": (
            f"Small supplementary sample (n={len(successful)} successful listings); "
            "not a substitute for cross-validation or the reserved holdout."
        ),
        "source_limitation_note": (
            "All listings come from automobile.tn, the same source as the training data."
        ),
    }

    json_path = REPORT_DIR / "real_listing_evaluation.json"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)

    print("\n========== REAL LISTING EVALUATION ==========")
    print(f"Successful predictions : {report['successful_predictions']}")
    print(f"Skipped / failed        : {report['skipped_or_failed']}")
    print(f"MAE                     : {report['mae_dt']:,.2f} DT")
    print(f"RMSE                    : {report['rmse_dt']:,.2f} DT")
    print(f"R²                      : {report['r2']}")
    print(
        "Mean percentage error  : "
        f"{report['mean_percentage_error']}%"
    )
    print(
        "Median absolute error  : "
        f"{report['median_absolute_error_dt']:,.2f} DT"
    )

    print("\nReports saved:")
    print(csv_path)
    print(json_path)


def main():
    parser = argparse.ArgumentParser(
        description="Scrape fresh car listings and test the ML model."
    )

    parser.add_argument(
        "--start-page",
        type=int,
        default=110
    )

    parser.add_argument(
        "--end-page",
        type=int,
        default=119
    )

    parser.add_argument(
        "--max-cars",
        type=int,
        default=None
    )

    args = parser.parse_args()

    if args.start_page < 1 or args.end_page < args.start_page:
        parser.error("Invalid page range.")

    cars = scrape_pages(
        start_page=args.start_page,
        end_page=args.end_page,
        max_cars=args.max_cars
    )

    print(f"\nTotal new listings collected: {len(cars)}")

    if not cars:
        print("No new listings were collected.")
        return

    results = process_mockups(cars)
    generate_report(results)


if __name__ == "__main__":
    main()
