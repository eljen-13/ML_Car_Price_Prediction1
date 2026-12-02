
"""Local deployment and smoke testing for the Tunisian used-car price model."""

import argparse
import json
import math
from functools import lru_cache
from numbers import Real
from pathlib import Path

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent
DATA_PATH = ROOT_DIR / "data" / "dataset_prepare.csv"
MODEL_PATH = ROOT_DIR / "models" / "selected_price_pipeline.joblib"
MODEL_CARD_PATH = ROOT_DIR / "models" / "model_card.json"

CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "fuel",
    "transmission",
    "drivetrain",
]

NUMERIC_FEATURES = [
    "year",
    "mileage_km",
    "fiscal_power_cv",
]

REQUIRED_FEATURES = [
    "brand",
    "model",
    "year",
    "mileage_km",
    "fuel",
    "transmission",
    "fiscal_power_cv",
    "drivetrain",
]


@lru_cache(maxsize=1)
def load_model():
    """Load the fitted preprocessing and prediction pipeline."""

    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Run python modelisation.py first."
        )

    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def load_model_card():
    """Load metadata generated during model training."""

    if not MODEL_CARD_PATH.is_file():
        raise FileNotFoundError(
            f"Model card not found: {MODEL_CARD_PATH}\n"
            "Run python modelisation.py first."
        )

    with MODEL_CARD_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize_car(car):
    """Validate and normalize user-provided car characteristics."""

    if not isinstance(car, dict):
        raise ValueError("Input must be a dictionary.")

    missing = [
        field for field in REQUIRED_FEATURES
        if field not in car
    ]

    if missing:
        raise ValueError(
            "Missing required fields: " + ", ".join(missing)
        )

    normalized = {}

    # Normalize categorical fields against the training categories.
    card = load_model_card()
    known = card["categories_seen_in_training"]

    for field in CATEGORICAL_FEATURES:
        value = car[field]

        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")

        value = value.strip()

        # Match the canonical spelling used during training.
        matches = [
            category
            for category in known[field]
            if category.casefold() == value.casefold()
        ]

        normalized[field] = matches[0] if matches else value

    # Validate year.
    year = car["year"]

    if isinstance(year, bool) or not isinstance(year, Real):
        raise ValueError("year must be an integer.")

    if not math.isfinite(float(year)) or not float(year).is_integer():
        raise ValueError("year must be a valid integer.")

    year = int(year)
    current_year = pd.Timestamp.now().year

    if not 1950 <= year <= current_year:
        raise ValueError(
            f"year must be between 1950 and {current_year}."
        )

    normalized["year"] = year

    # Validate mileage and fiscal power.
    for field in ["mileage_km", "fiscal_power_cv"]:
        value = car[field]

        if isinstance(value, bool) or not isinstance(value, Real):
            raise ValueError(f"{field} must be numeric.")

        value = float(value)

        if not math.isfinite(value):
            raise ValueError(f"{field} must be finite.")

        if field == "mileage_km" and value < 0:
            raise ValueError("mileage_km cannot be negative.")

        if field == "fiscal_power_cv" and value <= 0:
            raise ValueError("fiscal_power_cv must be positive.")

        normalized[field] = value

    return normalized


def validate_car(car):
    """Backward-compatible validation function."""
    normalize_car(car)


def predict_price(car):
    """Predict the asking price of a used car."""

    car = normalize_car(car)

    pipeline = load_model()
    card = load_model_card()

    input_frame = pd.DataFrame(
        [{field: car[field] for field in REQUIRED_FEATURES}]
    )

    prediction = float(pipeline.predict(input_frame)[0])

    if not math.isfinite(prediction):
        raise ValueError("The model returned an invalid prediction.")

    warnings = []

    # Warn about categories not present in training.
    known = card["categories_seen_in_training"]

    for field in CATEGORICAL_FEATURES:
        if car[field] not in known[field]:
            warnings.append(
                f"Unknown {field}: '{car[field]}'. "
                "The estimate may be less reliable."
            )

    # Warn about extrapolation outside the training price range.
    price_range = card.get("training_price_range_dt")

    if price_range and (
        prediction < price_range[0]
        or prediction > price_range[1]
    ):
        warnings.append(
            "Predicted price is outside the training price range."
        )

    metrics = card.get("metrics", {}).get("selected_cv", {})
    typical_error = metrics.get("mae_mean_dt")

    return {
        "prix_estime_dt": int(round(prediction / 100) * 100),
        "erreur_typique_dt": (
            round(float(typical_error), 2)
            if typical_error is not None else None
        ),
        "avertissements": warnings,
    }


def get_sample_car():
    """Get a real example from the prepared dataset."""

    if not DATA_PATH.is_file():
        raise FileNotFoundError(
            "Prepared dataset not found. Run preparation.py first."
        )

    df = pd.read_csv(DATA_PATH)

    if df.empty:
        raise ValueError("Prepared dataset is empty.")

    missing = [
        field for field in REQUIRED_FEATURES
        if field not in df.columns
    ]

    if missing:
        raise ValueError(
            "Dataset is missing columns: " + ", ".join(missing)
        )

    # Select a real row containing all required values.
    valid = df.dropna(subset=REQUIRED_FEATURES)

    if valid.empty:
        raise ValueError("No complete sample is available.")

    return valid.iloc[0][REQUIRED_FEATURES].to_dict()


def display_prediction(car):
    """Display a prediction in a readable format."""

    result = predict_price(car)

    print("\n========== PREDICTION RESULT ==========")

    print(f"Brand       : {car['brand']}")
    print(f"Model       : {car['model']}")
    print(f"Year        : {car['year']}")
    print(f"Mileage     : {car['mileage_km']} km")

    print("--------------------------------------")

    print(
        f"Estimated price: "
        f"{result['prix_estime_dt']:,} DT"
    )

    if result["erreur_typique_dt"] is not None:
        print(
            f"Typical CV MAE : "
            f"{result['erreur_typique_dt']:,.2f} DT"
        )

    if result["avertissements"]:
        print("\nWarnings:")

        for warning in result["avertissements"]:
            print(f"- {warning}")
    else:
        print("\nNo category or range warnings.")

    print("======================================")

    return result


def run_model_check():
    """Check model artifacts and run a prediction on a real dataset row."""

    print("\n========== MODEL HEALTH CHECK ==========")

    card = load_model_card()
    pipeline = load_model()

    print("Model file       : OK")
    print("Model card       : OK")
    print(f"Selected model   : {card['selected_model']}")
    print(f"Training rows    : {card['training_rows']}")
    print(f"Training date    : {card['training_date']}")

    print("\nTesting prediction...")

    car = get_sample_car()
    result = display_prediction(car)

    print("\nMODEL CHECK PASSED")
    return result


def interactive_mode():
    """Ask the user for car characteristics."""

    print("\n========== CAR PRICE PREDICTION ==========")

    car = {}

    card = load_model_card()
    known = card["categories_seen_in_training"]

    for field in CATEGORICAL_FEATURES:
        default = known[field][0] if known[field] else ""

        value = input(
            f"{field} [{default}]: "
        ).strip()

        car[field] = value if value else default

    for field in NUMERIC_FEATURES:
        while True:
            try:
                value = input(f"{field}: ").strip()
                car[field] = float(value)
                break
            except ValueError:
                print("Please enter a valid number.")

    display_prediction(car)


def main():
    parser = argparse.ArgumentParser(
        description="Tunisian used-car price prediction deployment."
    )

    group = parser.add_mutually_exclusive_group()

    group.add_argument(
        "--sample",
        action="store_true",
        help="Test the model using a real prepared dataset row.",
    )

    group.add_argument(
        "--check",
        action="store_true",
        help="Check model files and run a prediction.",
    )

    group.add_argument(
        "--car",
        type=str,
        help="Predict using a JSON car description.",
    )

    args = parser.parse_args()

    try:
        if args.check:
            run_model_check()

        elif args.sample:
            car = get_sample_car()
            display_prediction(car)

        elif args.car:
            car = json.loads(args.car)
            display_prediction(car)

        else:
            interactive_mode()

    except (ValueError, FileNotFoundError, KeyError) as error:
        print(f"\nERROR: {error}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
