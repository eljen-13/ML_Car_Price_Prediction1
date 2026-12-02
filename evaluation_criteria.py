"""Load and validate the project's configurable A1 evaluation criterion."""

import json
import math
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parent
CRITERIA_PATH = ROOT_DIR / "evaluation_criteria.json"


def load_evaluation_criteria() -> dict[str, Any]:
    """Return the validated A1 criterion and its derived DT threshold.

    Raises:
        FileNotFoundError: If the project criterion file is missing.
        ValueError: If its values are invalid.
    """

    with CRITERIA_PATH.open(encoding="utf-8") as file:
        criteria = json.load(file)

    relative_mae = criteria.get("MAX_RELATIVE_MAE")
    reference_median = criteria.get("REFERENCE_MEDIAN_PRICE_DT")
    if (
        isinstance(relative_mae, bool)
        or not isinstance(relative_mae, (int, float))
        or not math.isfinite(relative_mae)
        or relative_mae <= 0
    ):
        raise ValueError("MAX_RELATIVE_MAE must be a positive finite number.")
    if (
        isinstance(reference_median, bool)
        or not isinstance(reference_median, (int, float))
        or not math.isfinite(reference_median)
        or reference_median <= 0
    ):
        raise ValueError(
            "REFERENCE_MEDIAN_PRICE_DT must be a positive finite number."
        )

    criteria["A1_MAE_THRESHOLD_DT"] = (
        float(relative_mae) * float(reference_median)
    )
    return criteria
