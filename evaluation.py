"""Evaluate the selected pipeline once on the reserved hold-out test set."""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from modelisation import (
    DATA_DIR,
    MODELS_DIR,
    ROOT_DIR,
    TARGET,
    load_dataset,
    split_dataset,
)


# Historical A1 proposal from the 36-row snapshot. Keep this value for the
# recorded evaluation; agree on a new criterion before evaluating a new holdout.
A1_MAE_THRESHOLD_DT = 8775.0
MODEL_PATH = MODELS_DIR / "selected_price_pipeline.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_PATH = DATA_DIR / "resultats_modeles.csv"


def main() -> None:
    """Score only the selected final pipeline on the reserved test partition."""
    df = load_dataset()
    _, X_test, _, y_test = split_dataset(df)
    if not MODEL_PATH.exists() or not MODEL_CARD_PATH.exists():
        raise FileNotFoundError(
            "Modèle ou fiche modèle absent; exécuter d'abord modelisation.py."
        )

    pipeline = joblib.load(MODEL_PATH)
    with MODEL_CARD_PATH.open(encoding="utf-8") as file:
        model_card = json.load(file)

    predictions = pipeline.predict(X_test)
    absolute_errors = np.abs(y_test.to_numpy() - predictions)
    mae = float(mean_absolute_error(y_test, predictions))
    mse = float(mean_squared_error(y_test, predictions))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, predictions))
    relative_mae = float(mae / y_test.mean())

    cv_metrics = model_card["metrics"]["selected_cv"]
    rf_cv = pd.read_csv(DATA_DIR / "comparaison_cv.csv").set_index("modele")
    dummy_mae = float(rf_cv.loc["Dummy moyenne", "cv_mae_moyenne_dt"])
    beats_dummy = cv_metrics["mae_mean_dt"] < dummy_mae
    meets_cv_threshold = cv_metrics["mae_mean_dt"] <= A1_MAE_THRESHOLD_DT
    meets_test_threshold = mae <= A1_MAE_THRESHOLD_DT

    if beats_dummy and meets_cv_threshold and meets_test_threshold:
        verdict = "Déployer avec avertissements"
    else:
        verdict = "Améliorer d'abord"

    protocol = (
        "CV 5 plis sur entraînement; test hold-out 25% évalué une seule fois "
        "après sélection"
    )
    results = pd.DataFrame(
        [
            {
                "modele": model_card["selected_model"],
                "protocole_evaluation": protocol,
                "cv_mae_moyenne_dt": cv_metrics["mae_mean_dt"],
                "cv_mae_ecart_type_dt": cv_metrics["mae_std_dt"],
                "cv_rmse_moyenne_dt": cv_metrics["rmse_mean_dt"],
                "cv_rmse_ecart_type_dt": cv_metrics["rmse_std_dt"],
                "cv_r2_moyenne": cv_metrics["r2_mean"],
                "loo_mae_dt": model_card["metrics"]["selected_loo_training"]["mae_dt"],
                "oob_r2_random_forest": model_card["metrics"][
                    "random_forest_oob_r2"
                ],
                "test_mae_dt": mae,
                "test_rmse_dt": rmse,
                "test_mse_dt2": mse,
                "test_r2": r2,
                "test_mae_relative_moyenne_pct": relative_mae * 100,
                "verdict": verdict,
            }
        ]
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)

    error_analysis = X_test[["brand", "model", "year"]].copy()
    error_analysis["prix_reel_dt"] = y_test.to_numpy()
    error_analysis["prix_predit_dt"] = predictions
    error_analysis["erreur_absolue_dt"] = absolute_errors
    worst = error_analysis.nlargest(min(5, len(error_analysis)), "erreur_absolue_dt")
    worst.to_csv(DATA_DIR / "erreurs_test.csv", index=False)

    _plot_predictions(y_test.to_numpy(), predictions)
    _plot_absolute_errors(y_test.to_numpy(), absolute_errors)
    _plot_cv_scores(rf_cv.reset_index())
    _plot_feature_importance()

    model_card["metrics"]["holdout_test"] = {
        "protocol": protocol,
        "rows": int(len(y_test)),
        "mae_dt": mae,
        "rmse_dt": rmse,
        "mse_dt2": mse,
        "r2": r2,
        "relative_mae_of_test_mean": relative_mae,
    }
    model_card["evaluation_verdict"] = verdict
    model_card["a1_proposed_mae_threshold_dt"] = A1_MAE_THRESHOLD_DT
    with MODEL_CARD_PATH.open("w", encoding="utf-8") as file:
        json.dump(model_card, file, ensure_ascii=False, indent=2)

    print("========== ÉVALUATION FINALE (TEST) ==========")
    print(f"Modèle : {model_card['selected_model']}")
    print(f"n_train : {model_card['validation']['train_test_split']['training_rows']}")
    print(f"n_test : {len(y_test)} (test évalué une seule fois)")
    print(f"MAE CV : {cv_metrics['mae_mean_dt']:.2f} ± {cv_metrics['mae_std_dt']:.2f} DT")
    print(f"RMSE CV : {cv_metrics['rmse_mean_dt']:.2f} ± {cv_metrics['rmse_std_dt']:.2f} DT")
    print(f"R² CV : {cv_metrics['r2_mean']:.4f}")
    print(f"MAE LOO entraînement : {model_card['metrics']['selected_loo_training']['mae_dt']:.2f} DT")
    print(f"R² OOB Random Forest : {model_card['metrics']['random_forest_oob_r2']:.4f}")
    print(f"MAE test : {mae:.2f} DT")
    print(f"RMSE test : {rmse:.2f} DT")
    print(f"MSE test : {mse:.2f} DT²")
    print(f"R² test : {r2:.4f}")
    print(f"MAE relative à la moyenne test : {relative_mae:.1%}")
    print(f"Bat le Dummy en CV : {'oui' if beats_dummy else 'non'}")
    print(
        "Seuil A1 provisoire respecté (CV/test) : "
        f"{'oui' if meets_cv_threshold and meets_test_threshold else 'non'}"
    )
    print(f"Verdict : {verdict} (seuil à valider avec l'équipe)")
    print("\nCinq erreurs absolues les plus élevées du test :")
    print(worst.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    print(f"\nMétriques enregistrées : {RESULTS_PATH}")
    print(f"Erreurs test enregistrées : {DATA_DIR / 'erreurs_test.csv'}")


def _plot_predictions(actual: np.ndarray, predicted: np.ndarray) -> None:
    """Save predicted-versus-actual plot with the identity line."""
    low = float(min(actual.min(), predicted.min()))
    high = float(max(actual.max(), predicted.max()))
    fig, axis = plt.subplots(figsize=(7, 6))
    axis.scatter(actual, predicted)
    axis.plot([low, high], [low, high], linestyle="--", color="red")
    axis.set(title="Prix réels et estimés sur le test", xlabel="Prix réel (DT)", ylabel="Prix estimé (DT)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "prix_reel_vs_estime.png", dpi=150)
    plt.close(fig)


def _plot_absolute_errors(actual: np.ndarray, errors: np.ndarray) -> None:
    """Save absolute error versus actual price for the hold-out rows."""
    fig, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(actual, errors)
    axis.set(
        title="Erreur absolue selon le prix réel (test)",
        xlabel="Prix réel (DT)",
        ylabel="Erreur absolue (DT)",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "erreur_absolue_test.png", dpi=150)
    plt.close(fig)


def _plot_cv_scores(results: pd.DataFrame) -> None:
    """Save CV MAE mean and fold standard deviation by model."""
    ordered = results.sort_values("cv_mae_moyenne_dt")
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        ordered["modele"],
        ordered["cv_mae_moyenne_dt"],
        yerr=ordered["cv_mae_ecart_type_dt"],
        capsize=4,
    )
    axis.set(
        title="MAE en validation croisée par modèle",
        xlabel="Modèle",
        ylabel="MAE moyenne ± écart-type (DT)",
    )
    axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mae_validation_croisee.png", dpi=150)
    plt.close(fig)


def _plot_feature_importance() -> None:
    """Save Random Forest importances aggregated to original feature columns."""
    importance = pd.read_csv(DATA_DIR / "importance_random_forest.csv")
    fig, axis = plt.subplots(figsize=(8, 5))
    ordered = importance.sort_values("importance")
    axis.barh(ordered["variable"], ordered["importance"])
    axis.set(
        title="Importance RF agrégée par variable d'origine",
        xlabel="Importance (réduction d'impureté)",
        ylabel="Variable",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "importance_random_forest.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
