"""Compare regression pipelines using cross-validation on training data only."""

import json
import platform
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    LeaveOneOut,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    PolynomialFeatures,
    StandardScaler,
)
from sklearn.tree import DecisionTreeRegressor


# Fixed split and CV settings make comparisons reproducible (course Ch.2).
RANDOM_STATE = 42
TEST_SIZE = 0.25
N_SPLITS = 5
DATA_PATH = Path(__file__).resolve().parent / "data" / "dataset_prepare.csv"
DATA_DIR = DATA_PATH.parent
ROOT_DIR = DATA_PATH.parent.parent
MODELS_DIR = ROOT_DIR / "models"
TARGET = "price_dt"
NUMERIC_FEATURES = ["year", "mileage_km", "fiscal_power_cv"]
CATEGORICAL_FEATURES = ["brand", "model", "fuel", "transmission", "drivetrain"]
EXPECTED_COLUMNS = [
    "brand",
    "model",
    "year",
    "mileage_km",
    "fuel",
    "transmission",
    "fiscal_power_cv",
    "drivetrain",
    TARGET,
]
SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}
# The grid includes odd/even k and the nearest integer to sqrt(n_train).
KNN_NEIGHBORS = [2, 3, 5, 6, 9, 12]
TREE_GRID = {
    "model__max_depth": [3, 5, 8, None],
    "model__min_samples_leaf": [1, 2, 3, 5],
}
# RF grid covers tree count, tree size and q=max_features (course Ch.4).
RF_GRID = {
    "model__n_estimators": [100, 300, 500],
    "model__max_depth": [3, 5, 8, None],
    "model__min_samples_leaf": [1, 2, 3, 5],
    "model__max_features": ["sqrt", 0.33, None],
}
# When models are within one CV standard deviation, prefer the simpler family.
SIMPLICITY_ORDER = {
    "Dummy moyenne": 0,
    "Régression linéaire": 1,
    "KNN": 2,
    "Régression polynomiale degré 2": 3,
    "Arbre de décision": 4,
    "Random Forest": 5,
}


def load_dataset() -> pd.DataFrame:
    """Load and fail fast on schema, type, missingness and validity issues."""
    df = pd.read_csv(DATA_PATH)
    assert list(df.columns) == EXPECTED_COLUMNS, "Colonnes inattendues."
    assert not df.isna().any().any(), "Le jeu préparé contient des valeurs manquantes."
    assert not df.duplicated().any(), "Le jeu préparé contient des lignes dupliquées."
    for column in NUMERIC_FEATURES + [TARGET]:
        assert pd.api.types.is_numeric_dtype(df[column]), (
            f"La colonne {column} doit être numérique."
        )
    for column in CATEGORICAL_FEATURES:
        assert (
            pd.api.types.is_string_dtype(df[column])
            or pd.api.types.is_object_dtype(df[column])
        ), f"La colonne {column} doit être catégorielle."
    assert (df[TARGET] > 0).all(), "Les prix doivent être strictement positifs."
    assert df["year"].between(1950, 2026).all(), "Année hors des bornes attendues."
    assert (df["mileage_km"] >= 0).all(), "Le kilométrage ne peut pas être négatif."
    assert (df["fiscal_power_cv"] > 0).all(), "La puissance fiscale doit être positive."
    return df


def split_dataset(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Create the fixed train/test split; callers must reserve the test split."""
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


def build_pipeline(estimator, numeric_strategy: str) -> Pipeline:
    """Keep encoders and numeric transforms inside each CV training fold."""
    if numeric_strategy == "standard":
        numeric_transformer = StandardScaler()
    elif numeric_strategy == "minmax":
        numeric_transformer = MinMaxScaler()
    elif numeric_strategy == "polynomial":
        numeric_transformer = Pipeline(
            [
                ("polynomial", PolynomialFeatures(degree=2, include_bias=False)),
                ("scaler", StandardScaler()),
            ]
        )
    elif numeric_strategy == "passthrough":
        numeric_transformer = "passthrough"
    else:
        raise ValueError(f"Stratégie numérique inconnue : {numeric_strategy}")

    preprocessing = ColumnTransformer(
        [
            ("num", numeric_transformer, NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline([("prep", preprocessing), ("model", estimator)])


def make_cv() -> KFold:
    """Return a fresh deterministic K-fold splitter."""
    return KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def _score_row(name: str, scores: dict[str, np.ndarray]) -> dict[str, object]:
    """Convert sklearn's signed fold scores into reportable values."""
    return {
        "modele": name,
        "cv_mae_moyenne_dt": float(-scores["test_mae"].mean()),
        "cv_mae_ecart_type_dt": float(scores["test_mae"].std()),
        "cv_rmse_moyenne_dt": float(-scores["test_rmse"].mean()),
        "cv_rmse_ecart_type_dt": float(scores["test_rmse"].std()),
        "cv_r2_moyenne": float(scores["test_r2"].mean()),
        "cv_r2_ecart_type": float(scores["test_r2"].std()),
        "mae_entrainement_moyenne_dt": float(-scores["train_mae"].mean()),
    }


def _run_grid_search(
    pipeline: Pipeline,
    parameter_grid: dict[str, list],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> GridSearchCV:
    """Tune a candidate using the same training-only CV and metrics."""
    search = GridSearchCV(
        pipeline,
        parameter_grid,
        scoring=SCORING,
        refit="mae",
        cv=make_cv(),
        return_train_score=True,
        n_jobs=1,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def _grid_score_row(name: str, search: GridSearchCV) -> dict[str, object]:
    """Summarize the best grid row without hiding fold variability."""
    result = search.cv_results_
    index = search.best_index_
    return {
        "modele": name,
        "cv_mae_moyenne_dt": float(-result["mean_test_mae"][index]),
        "cv_mae_ecart_type_dt": float(result["std_test_mae"][index]),
        "cv_rmse_moyenne_dt": float(-result["mean_test_rmse"][index]),
        "cv_rmse_ecart_type_dt": float(result["std_test_rmse"][index]),
        "cv_r2_moyenne": float(result["mean_test_r2"][index]),
        "cv_r2_ecart_type": float(result["std_test_r2"][index]),
        "mae_entrainement_moyenne_dt": float(-result["mean_train_mae"][index]),
    }


def _save_rf_grid(search: GridSearchCV) -> None:
    """Persist every tried forest configuration and its CV metrics."""
    rows = []
    results = search.cv_results_
    for index, parameters in enumerate(results["params"]):
        rows.append(
            {
                "configuration": json.dumps(parameters, ensure_ascii=False, sort_keys=True),
                "rang_mae": int(results["rank_test_mae"][index]),
                "cv_mae_moyenne_dt": float(-results["mean_test_mae"][index]),
                "cv_mae_ecart_type_dt": float(results["std_test_mae"][index]),
                "cv_rmse_moyenne_dt": float(-results["mean_test_rmse"][index]),
                "cv_rmse_ecart_type_dt": float(results["std_test_rmse"][index]),
                "cv_r2_moyenne": float(results["mean_test_r2"][index]),
                "cv_r2_ecart_type": float(results["std_test_r2"][index]),
                "mae_entrainement_moyenne_dt": float(-results["mean_train_mae"][index]),
            }
        )
    pd.DataFrame(rows).to_csv(DATA_DIR / "grille_random_forest.csv", index=False)


def _save_rf_importance(search: GridSearchCV) -> pd.DataFrame:
    """Aggregate one-hot forest importances back to original input columns."""
    pipeline = search.best_estimator_
    feature_names = pipeline.named_steps["prep"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    aggregated = {feature: 0.0 for feature in NUMERIC_FEATURES + CATEGORICAL_FEATURES}

    for transformed_name, importance in zip(feature_names, importances):
        original_name = transformed_name.split("__", maxsplit=1)[-1]
        source = next(
            (
                feature
                for feature in aggregated
                if original_name == feature or original_name.startswith(f"{feature}_")
            ),
            None,
        )
        if source is None:
            raise ValueError(
                f"Impossible d'associer l'importance {transformed_name} "
                "à une variable d'origine."
            )
        aggregated[source] += float(importance)

    importance_df = pd.DataFrame(
        [{"variable": name, "importance": value} for name, value in aggregated.items()]
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(DATA_DIR / "importance_random_forest.csv", index=False)
    return importance_df


def _report_data_quality(df: pd.DataFrame) -> None:
    """Print the A0 summaries and IQR flags without removing observations."""
    print("========== CONTRÔLE PRÉLIMINAIRE (A0) ==========")
    print(f"Dimensions : {df.shape}")
    print("Valeurs manquantes :", int(df.isna().sum().sum()))
    print("Lignes dupliquées :", int(df.duplicated().sum()))
    print("\nStatistiques numériques :")
    print(df[NUMERIC_FEATURES + [TARGET]].describe().round(2).to_string())
    print("\nCardinalités catégorielles :")
    print(df[CATEGORICAL_FEATURES].nunique().to_string())
    for column in [TARGET, "mileage_km", "year"]:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged = df[(df[column] < lower) | (df[column] > upper)]
        print(
            f"IQR {column}: bornes [{lower:.2f}, {upper:.2f}], "
            f"{len(flagged)} observation(s) signalée(s)."
        )


def _loo_metrics(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, float]:
    """Estimate selected-pipeline errors with LOO over training data only."""
    predictions = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=LeaveOneOut(),
        n_jobs=1,
    )
    return {
        "mae_dt": float(mean_absolute_error(y_train, predictions)),
        "rmse_dt": float(np.sqrt(mean_squared_error(y_train, predictions))),
        "r2": float(r2_score(y_train, predictions)),
    }


def main() -> None:
    """Run A0-A6 modeling, compare candidates, and save the selected pipeline."""
    df = load_dataset()
    _report_data_quality(df)
    X_train, X_test, y_train, _ = split_dataset(df)
    cv = make_cv()

    print("\n========== PROTOCOLE DE VALIDATION (A2) ==========")
    fold_sizes = [len(validation) for _, validation in cv.split(X_train)]
    print(f"Entraînement : {len(X_train)}; test réservé : {len(X_test)}")
    print(f"Tailles des plis CV sur l'entraînement : {fold_sizes}")
    print(
        "LOO sera calculée sur l'entraînement seulement; "
        "le test reste inutilisé jusqu'à evaluation.py."
    )

    candidates: dict[str, Pipeline] = {}
    rows: list[dict[str, object]] = []

    simple_candidates = {
        "Dummy moyenne": build_pipeline(DummyRegressor(strategy="mean"), "passthrough"),
        "Régression linéaire": build_pipeline(LinearRegression(), "standard"),
        "Régression polynomiale degré 2": build_pipeline(
            LinearRegression(), "polynomial"
        ),
    }
    for name, pipeline in simple_candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=SCORING,
            return_train_score=True,
            n_jobs=1,
            error_score="raise",
        )
        candidates[name] = pipeline
        rows.append(_score_row(name, scores))

    knn_search = _run_grid_search(
        build_pipeline(KNeighborsRegressor(), "minmax"),
        {"model__n_neighbors": KNN_NEIGHBORS},
        X_train,
        y_train,
    )
    candidates["KNN"] = knn_search.best_estimator_
    rows.append(_grid_score_row("KNN", knn_search))

    tree_search = _run_grid_search(
        build_pipeline(
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            "passthrough",
        ),
        TREE_GRID,
        X_train,
        y_train,
    )
    candidates["Arbre de décision"] = tree_search.best_estimator_
    rows.append(_grid_score_row("Arbre de décision", tree_search))

    # Bootstrap samples create trees; each split considers q random attributes;
    # regression predictions are the average across the forest (course Ch.4).
    rf_pipeline = build_pipeline(
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            bootstrap=True,
            oob_score=True,
        ),
        "passthrough",
    )
    rf_search = _run_grid_search(rf_pipeline, RF_GRID, X_train, y_train)
    candidates["Random Forest"] = rf_search.best_estimator_
    rows.append(_grid_score_row("Random Forest", rf_search))
    _save_rf_grid(rf_search)
    importance_df = _save_rf_importance(rf_search)
    rf_oob_r2 = float(rf_search.best_estimator_.named_steps["model"].oob_score_)

    # Within one fold standard deviation, prefer a simpler family.
    results = pd.DataFrame(rows)
    best_cv_row = results.loc[results["cv_mae_moyenne_dt"].idxmin()]
    one_std_limit = (
        best_cv_row["cv_mae_moyenne_dt"] + best_cv_row["cv_mae_ecart_type_dt"]
    )
    eligible = results[results["cv_mae_moyenne_dt"] <= one_std_limit].copy()
    eligible["complexite"] = eligible["modele"].map(SIMPLICITY_ORDER)
    selected_name = str(
        eligible.sort_values(["complexite", "cv_mae_moyenne_dt"]).iloc[0]["modele"]
    )
    results["retenu"] = results["modele"].eq(selected_name)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(DATA_DIR / "comparaison_cv.csv", index=False)

    selected_pipeline = candidates[selected_name]
    selected_pipeline.fit(X_train, y_train)
    model_path = MODELS_DIR / "selected_price_pipeline.joblib"
    joblib.dump(selected_pipeline, model_path)

    loo = _loo_metrics(selected_pipeline, X_train, y_train)
    selected_row = results.loc[results["modele"] == selected_name].iloc[0]
    rf_params = rf_search.best_params_
    model_card = {
        "training_date": date.today().isoformat(),
        "library_versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "feature_types": {
            "numeric": NUMERIC_FEATURES,
            "categorical": CATEGORICAL_FEATURES,
        },
        "training_rows": int(len(X_train)),
        "training_price_range_dt": [
            float(y_train.min()),
            float(y_train.max()),
        ],
        "categories_seen_in_training": {
            column: sorted(X_train[column].astype(str).unique().tolist())
            for column in CATEGORICAL_FEATURES
        },
        "selected_model": selected_name,
        "selected_hyperparameters": selected_pipeline.named_steps[
            "model"
        ].get_params(deep=False),
        "random_forest_best_hyperparameters": rf_params,
        "validation": {
            "train_test_split": {
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "training_rows": int(len(X_train)),
                "reserved_test_rows": int(len(X_test)),
            },
            "cv_folds": N_SPLITS,
            "cv_random_state": RANDOM_STATE,
            "loo_scope": "training_only",
        },
        "metrics": {
            "selected_cv": {
                "mae_mean_dt": float(selected_row["cv_mae_moyenne_dt"]),
                "mae_std_dt": float(selected_row["cv_mae_ecart_type_dt"]),
                "rmse_mean_dt": float(selected_row["cv_rmse_moyenne_dt"]),
                "rmse_std_dt": float(selected_row["cv_rmse_ecart_type_dt"]),
                "r2_mean": float(selected_row["cv_r2_moyenne"]),
                "r2_std": float(selected_row["cv_r2_ecart_type"]),
                "train_mae_mean_dt": float(
                    selected_row["mae_entrainement_moyenne_dt"]
                ),
            },
            "selected_loo_training": loo,
            "random_forest_oob_r2": rf_oob_r2,
            "holdout_test": None,
        },
        "random_forest_aggregated_importance": {
            row["variable"]: float(row["importance"])
            for _, row in importance_df.iterrows()
        },
        "known_limits": [
            "Jeu de données de petite taille, issu d'une seule source.",
            "Les prix sont des prix demandés et non des prix de vente.",
            "Les marques et modèles rares sont peu représentés.",
            "Les performances peuvent évoluer avec le marché.",
            "Un modèle basé sur les arbres ne peut pas extrapoler au-delà des prix observés.",
        ],
        "model_file": str(model_path.relative_to(ROOT_DIR)),
    }
    with (MODELS_DIR / "model_card.json").open("w", encoding="utf-8") as file:
        json.dump(model_card, file, ensure_ascii=False, indent=2)

    print("\n========== COMPARAISON CV (DT) ==========")
    print(
        results[
            [
                "modele",
                "cv_mae_moyenne_dt",
                "cv_mae_ecart_type_dt",
                "cv_rmse_moyenne_dt",
                "cv_r2_moyenne",
                "mae_entrainement_moyenne_dt",
                "retenu",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.2f}")
    )
    print(f"\nModèle retenu : {selected_name}")
    print(f"Règle de simplicité : MAE ≤ {one_std_limit:.2f} DT (meilleur + 1 écart-type)")
    print(f"MAE LOO entraînement : {loo['mae_dt']:.2f} DT")
    print(f"RMSE LOO entraînement : {loo['rmse_dt']:.2f} DT")
    print(f"R² LOO entraînement : {loo['r2']:.4f}")
    print(f"R² OOB Random Forest : {rf_oob_r2:.4f}")
    print(f"Meilleurs hyperparamètres RF : {rf_params}")
    print(f"Pipeline sauvegardé : {model_path}")
    print(f"Grille RF complète : {DATA_DIR / 'grille_random_forest.csv'}")


if __name__ == "__main__":
    main()
