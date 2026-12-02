"""Load the trained pipeline and predict used-car asking prices."""

import argparse
import json
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline


ROOT_DIR = Path(__file__).resolve().parent
MODEL_PATH = ROOT_DIR / "models" / "selected_price_pipeline.joblib"
MODEL_CARD_PATH = ROOT_DIR / "models" / "model_card.json"
CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "fuel",
    "transmission",
    "drivetrain",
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
def load_model() -> Pipeline:
    """Load the serialized preprocessing-and-model pipeline once.

    Returns:
        The fitted scikit-learn pipeline.

    Raises:
        FileNotFoundError: If model training has not produced the artifact.
    """
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(
            "Modèle absent. Exécutez d'abord `python modelisation.py`."
        )
    return joblib.load(MODEL_PATH)


@lru_cache(maxsize=1)
def _load_model_card() -> dict[str, Any]:
    """Load model metadata and categories seen during training once."""
    if not MODEL_CARD_PATH.is_file():
        raise FileNotFoundError(
            "Fiche modèle absente. Exécutez d'abord `python modelisation.py`."
        )
    with MODEL_CARD_PATH.open(encoding="utf-8") as file:
        return json.load(file)


def validate_car(car: dict[str, object]) -> None:
    """Validate required input fields and ranges.

    Args:
        car: Car attributes supplied by the user.

    Raises:
        ValueError: If the input is missing fields or has invalid values.
    """
    if not isinstance(car, dict):
        raise ValueError("L'entrée doit être un dictionnaire de caractéristiques.")

    missing = [field for field in REQUIRED_FEATURES if field not in car]
    if missing:
        raise ValueError(f"Champs obligatoires manquants : {', '.join(missing)}.")

    for field in CATEGORICAL_FEATURES:
        value = car[field]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Le champ « {field} » doit être un texte non vide.")

    year = car["year"]
    if isinstance(year, bool) or not isinstance(year, int):
        raise ValueError("Le champ « year » doit être une année entière.")
    current_year = pd.Timestamp.now().year
    if not 1950 <= year <= current_year:
        raise ValueError(
            f"L'année doit être comprise entre 1950 et {current_year}."
        )

    for field, minimum, inclusive in [
        ("mileage_km", 0, True),
        ("fiscal_power_cv", 0, False),
    ]:
        value = car[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"Le champ « {field} » doit être numérique.")
        if not math.isfinite(float(value)):
            raise ValueError(f"Le champ « {field} » doit être une valeur finie.")
        valid = value >= minimum if inclusive else value > minimum
        if not valid:
            relation = "supérieur ou égal à 0" if inclusive else "strictement positif"
            raise ValueError(f"Le champ « {field} » doit être {relation}.")


def predict_price(car: dict[str, object]) -> dict[str, object]:
    """Estimate a car's asking price and warn about unseen categories.

    Args:
        car: Brand, model, year, mileage, fuel, transmission,
            fiscal power and drivetrain.

    Returns:
        A dictionary containing the rounded estimate, typical CV error and warnings.

    Raises:
        ValueError: If the input fields or values are invalid.
        FileNotFoundError: If model artifacts have not been generated.
    """
    validate_car(car)
    pipeline = load_model()
    model_card = _load_model_card()

    input_frame = pd.DataFrame([{field: car[field] for field in REQUIRED_FEATURES}])
    prediction = float(pipeline.predict(input_frame)[0])
    warnings = []
    seen_categories = model_card["categories_seen_in_training"]
    for field in CATEGORICAL_FEATURES:
        if car[field] not in seen_categories[field]:
            warnings.append(
                f"Valeur « {car[field]} » du champ « {field} » absente "
                "de l'entraînement; estimation moins fiable."
            )

    typical_error = model_card["metrics"]["selected_cv"]["mae_mean_dt"]
    return {
        "prix_estime_dt": int(round(prediction / 100) * 100),
        "erreur_typique_dt": round(float(typical_error), 2),
        "avertissements": warnings,
    }


def main() -> None:
    """Run a sample prediction or parse a car from JSON."""
    parser = argparse.ArgumentParser(
        description="Estimer le prix demandé d'une voiture d'occasion (DT)."
    )
    parser.add_argument(
        "--car",
        help="Caractéristiques au format JSON; sans argument, affiche deux exemples.",
    )
    args = parser.parse_args()

    if args.car:
        print(json.dumps(predict_price(json.loads(args.car)), ensure_ascii=False, indent=2))
        return

    examples = [
        {
            "brand": "Volkswagen",
            "model": "Passat",
            "year": 2017,
            "mileage_km": 400000,
            "fuel": "Essence",
            "transmission": "Manuelle",
            "fiscal_power_cv": 7,
            "drivetrain": "Traction",
        },
        {
            "brand": "Fiat",
            "model": "Fiorino",
            "year": 2020,
            "mileage_km": 96500,
            "fuel": "Diesel",
            "transmission": "Manuelle",
            "fiscal_power_cv": 5,
            "drivetrain": "Traction",
        },
    ]
    for example in examples:
        print(json.dumps(predict_price(example), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
