"""Evaluate one reserved holdout or reclassify its already-saved metrics."""

import argparse
import json

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    median_absolute_error,
    mean_squared_error,
    r2_score,
)

from evaluation_criteria import load_evaluation_criteria
from modelisation import (
    DATA_DIR,
    MODELS_DIR,
    ROOT_DIR,
    load_dataset,
    split_dataset,
)


MODEL_PATH = MODELS_DIR / "selected_price_pipeline.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card.json"
FIGURES_DIR = ROOT_DIR / "figures"
RESULTS_PATH = DATA_DIR / "resultats_modeles.csv"


def classify_saved_baseline() -> None:
    """Apply the configured A1 criterion to saved metrics without rescoring."""

    if not RESULTS_PATH.is_file():
        raise FileNotFoundError(
            f"Résultats enregistrés introuvables : {RESULTS_PATH}"
        )
    results = pd.read_csv(RESULTS_PATH)
    required = {"modele", "cv_mae_moyenne_dt", "test_mae_dt"}
    if not required.issubset(results.columns) or results.empty:
        raise ValueError(
            "Le CSV existant ne contient pas les métriques CV/test requises."
        )

    criteria = load_evaluation_criteria()
    threshold = criteria["A1_MAE_THRESHOLD_DT"]
    card = None
    if MODEL_CARD_PATH.is_file():
        with MODEL_CARD_PATH.open(encoding="utf-8") as file:
            card = json.load(file)

    for index, row in results.iterrows():
        accepted = (
            float(row["cv_mae_moyenne_dt"]) <= threshold
            and float(row["test_mae_dt"]) <= threshold
        )
        status = "critere_respecte" if accepted else "critere_non_respecte"
        results.loc[index, "a1_mae_threshold_dt"] = threshold
        results.loc[index, "a1_reference_median_price_dt"] = criteria[
            "REFERENCE_MEDIAN_PRICE_DT"
        ]
        results.loc[index, "a1_max_relative_mae"] = criteria[
            "MAX_RELATIVE_MAE"
        ]
        results.loc[index, "model_acceptance_status"] = status
        results.loc[
            index, "prototype_deployment_status"
        ] = "demonstrable_avec_avertissements"
        results.loc[index, "verdict"] = (
            "Critère A1 non atteint; prototype démontrable avec avertissements"
            if not accepted
            else "Critère A1 atteint; prototype démontrable avec avertissements"
        )

    results.to_csv(RESULTS_PATH, index=False)
    if card is not None:
        card["evaluation_criteria"] = criteria
        selected_model_matches = all(
            results["modele"] == card.get("selected_model")
        )
        if selected_model_matches:
            card["model_acceptance_status"] = results.iloc[0][
                "model_acceptance_status"
            ]
            card["prototype_deployment_status"] = (
                "demonstrable_avec_avertissements"
            )
            card["evaluation_verdict"] = results.iloc[0]["verdict"]
        else:
            card["model_acceptance_status"] = (
                "non_evalue_pour_le_nouveau_modele"
            )
            card["prototype_deployment_status"] = (
                "demonstrable_avec_avertissements"
            )
        if card.get("historical_holdout_baseline"):
            card["historical_holdout_baseline"][
                "model_acceptance_status"
            ] = results.iloc[0]["model_acceptance_status"]
            card["historical_holdout_baseline"][
                "prototype_deployment_status"
            ] = "demonstrable_avec_avertissements"
        with MODEL_CARD_PATH.open("w", encoding="utf-8") as file:
            json.dump(card, file, ensure_ascii=False, indent=2)

    print(
        "Métriques holdout existantes reclassées uniquement; "
        "aucune prédiction ni évaluation du test n'a été recalculée."
    )
    print(f"Seuil A1 provisoire : {threshold:.2f} DT")
    print(f"Statut : {results.iloc[0]['model_acceptance_status']}")


def main() -> None:
    """Score only the selected final pipeline on the reserved test partition."""

    if RESULTS_PATH.exists():
        raise FileExistsError(
            "Un résultat holdout existe déjà. Pour éviter une seconde "
            "évaluation du même test, le score n'est pas recalculé. "
            "Utilisez « python evaluation.py --classify-saved-baseline » "
            "pour appliquer le critère A1 aux métriques enregistrées."
        )

    df = load_dataset()
    X_train, X_test, y_train, y_test = split_dataset(df)
    if not MODEL_PATH.exists() or not MODEL_CARD_PATH.exists():
        raise FileNotFoundError(
            "Modèle ou fiche modèle absent; exécuter d'abord modelisation.py."
        )

    pipeline = joblib.load(MODEL_PATH)
    with MODEL_CARD_PATH.open(encoding="utf-8") as file:
        model_card = json.load(file)

    predictions = pipeline.predict(X_test)
    absolute_errors = np.abs(y_test.to_numpy() - predictions)
    residuals = predictions - y_test.to_numpy()
    mae = float(mean_absolute_error(y_test, predictions))
    median_ae = float(median_absolute_error(y_test, predictions))
    mse = float(mean_squared_error(y_test, predictions))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_test, predictions))
    relative_mae = float(mae / y_test.mean())

    cv_metrics = model_card["metrics"]["selected_cv"]
    criteria = load_evaluation_criteria()
    mae_threshold = criteria["A1_MAE_THRESHOLD_DT"]
    rf_cv = pd.read_csv(DATA_DIR / "comparaison_cv.csv").set_index("modele")
    meets_cv_threshold = cv_metrics["mae_mean_dt"] <= mae_threshold
    meets_test_threshold = mae <= mae_threshold
    acceptance_status = (
        "critere_respecte"
        if meets_cv_threshold and meets_test_threshold
        else "critere_non_respecte"
    )
    prototype_status = "demonstrable_avec_avertissements"
    verdict = (
        "Critère A1 atteint; prototype démontrable avec avertissements"
        if acceptance_status == "critere_respecte"
        else "Critère A1 non atteint; prototype démontrable avec avertissements"
    )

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
                "test_median_absolute_error_dt": median_ae,
                "test_r2": r2,
                "test_mae_relative_moyenne_pct": relative_mae * 100,
                "test_mae_relative_reference_median_pct": (
                    mae / criteria["REFERENCE_MEDIAN_PRICE_DT"] * 100
                ),
                "test_residual_mean_dt": float(np.mean(residuals)),
                "test_residual_median_dt": float(np.median(residuals)),
                "test_residual_std_dt": float(np.std(residuals)),
                "test_residual_p05_dt": float(np.quantile(residuals, 0.05)),
                "test_residual_p95_dt": float(np.quantile(residuals, 0.95)),
                "a1_mae_threshold_dt": mae_threshold,
                "a1_reference_median_price_dt": criteria[
                    "REFERENCE_MEDIAN_PRICE_DT"
                ],
                "a1_max_relative_mae": criteria["MAX_RELATIVE_MAE"],
                "model_acceptance_status": acceptance_status,
                "prototype_deployment_status": prototype_status,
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
    error_analysis["residu_dt"] = residuals
    worst = error_analysis.nlargest(min(5, len(error_analysis)), "erreur_absolue_dt")
    worst.to_csv(DATA_DIR / "erreurs_test.csv", index=False)
    error_analysis.to_csv(DATA_DIR / "residus_test.csv", index=False)
    _save_price_category_performance(y_train, y_test, predictions)

    _plot_predictions(y_test.to_numpy(), predictions)
    _plot_absolute_errors(y_test.to_numpy(), absolute_errors)
    _plot_residual_distribution(residuals)
    _plot_cv_scores(rf_cv.reset_index())
    _plot_feature_importance()

    model_card["metrics"]["holdout_test"] = {
        "protocol": protocol,
        "rows": int(len(y_test)),
        "mae_dt": mae,
        "rmse_dt": rmse,
        "mse_dt2": mse,
        "median_absolute_error_dt": median_ae,
        "r2": r2,
        "relative_mae_of_test_mean": relative_mae,
        "residual_distribution_dt": {
            "mean": float(np.mean(residuals)),
            "median": float(np.median(residuals)),
            "std": float(np.std(residuals)),
            "p05": float(np.quantile(residuals, 0.05)),
            "p95": float(np.quantile(residuals, 0.95)),
        },
    }
    model_card["evaluation_verdict"] = verdict
    model_card["evaluation_criteria"] = criteria
    model_card["model_acceptance_status"] = acceptance_status
    model_card["prototype_deployment_status"] = prototype_status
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
    print(f"Médiane des erreurs absolues test : {median_ae:.2f} DT")
    print(f"RMSE test : {rmse:.2f} DT")
    print(f"MSE test : {mse:.2f} DT²")
    print(f"R² test : {r2:.4f}")
    print(f"MAE relative à la moyenne test : {relative_mae:.1%}")
    print(
        f"Seuil A1 provisoire ({mae_threshold:.2f} DT) respecté "
        f"(CV/test) : {'oui' if meets_cv_threshold and meets_test_threshold else 'non'}"
    )
    print(f"Acceptation du modèle : {acceptance_status}")
    print(f"Déploiement prototype : {prototype_status}")
    print(f"Verdict : {verdict} (critère à valider avec l'équipe)")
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


def _plot_residual_distribution(residuals: np.ndarray) -> None:
    """Save a residual histogram for a future, authorized holdout evaluation."""

    fig, axis = plt.subplots(figsize=(7, 5))
    axis.hist(residuals, bins="auto")
    axis.axvline(0, linestyle="--", color="red")
    axis.set(
        title="Distribution des résidus sur le test",
        xlabel="Résidu (prix estimé - prix réel, DT)",
        ylabel="Nombre d'annonces",
    )
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "distribution_residus_test.png", dpi=150)
    plt.close(fig)


def _save_price_category_performance(
    y_train: pd.Series,
    y_test: pd.Series,
    predictions: np.ndarray,
) -> None:
    """Save metrics by price quartile boundaries derived from training only."""

    boundaries = np.unique(
        np.quantile(y_train.to_numpy(), [0.25, 0.5, 0.75])
    )
    edges = np.concatenate(([-np.inf], boundaries, [np.inf]))
    labels = [f"Tranche {index + 1}" for index in range(len(edges) - 1)]
    categories = pd.cut(y_test.to_numpy(), bins=edges, labels=labels)
    segmented = pd.DataFrame(
        {
            "categorie_prix": categories,
            "prix_reel_dt": y_test.to_numpy(),
            "prix_predit_dt": predictions,
        }
    )
    rows = []
    for label, group in segmented.groupby(
        "categorie_prix", observed=False
    ):
        if group.empty:
            continue
        rows.append(
            {
                "categorie_prix": str(label),
                "borne_inferieure_dt": float(
                    edges[labels.index(str(label))]
                ),
                "borne_superieure_dt": float(
                    edges[labels.index(str(label)) + 1]
                ),
                "n": int(len(group)),
                "mae_dt": float(
                    mean_absolute_error(
                        group["prix_reel_dt"], group["prix_predit_dt"]
                    )
                ),
                "rmse_dt": float(
                    np.sqrt(
                        mean_squared_error(
                            group["prix_reel_dt"], group["prix_predit_dt"]
                        )
                    )
                ),
            }
        )
    pd.DataFrame(rows).to_csv(
        DATA_DIR / "performance_par_tranche_prix.csv",
        index=False,
    )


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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--classify-saved-baseline",
        action="store_true",
        help=(
            "Appliquer le critère A1 aux métriques déjà enregistrées, "
            "sans recalculer les prédictions du holdout."
        ),
    )
    arguments = parser.parse_args()
    if arguments.classify_saved_baseline:
        classify_saved_baseline()
    else:
        main()
