
"""
Modélisation et comparaison des modèles de régression
Projet : Prédiction des prix des voitures d'occasion en Tunisie

Méthodologie :
- Séparation entraînement / test (75% / 25%)
- Prétraitement avec Pipeline et ColumnTransformer
- Comparaison par validation croisée à 5 plis
- Optimisation avec GridSearchCV
- Sélection du modèle final
- Sauvegarde du modèle et de sa fiche descriptive
"""

import json
import hashlib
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
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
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

from evaluation_criteria import load_evaluation_criteria


# ============================================================
# 1. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.25
N_SPLITS = 5

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"

DATA_PATH = DATA_DIR / "dataset_prepare.csv"

TARGET = "price_dt"

NUMERIC_FEATURES = [
    "year",
    "mileage_km",
    "fiscal_power_cv",
]

CATEGORICAL_FEATURES = [
    "brand",
    "model",
    "fuel",
    "transmission",
    "drivetrain",
]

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

# Hyperparameter grids

KNN_GRID = {
    "model__n_neighbors": [2, 3, 5, 6, 9, 12, 19],
}

TREE_GRID = {
    "model__max_depth": [3, 5, 8, None],
    "model__min_samples_leaf": [1, 2, 3, 5],
}

# 16 configurations instead of 144.
RF_GRID = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [5, None],
    "model__min_samples_leaf": [1, 3],
    "model__max_features": ["sqrt", None],
}

# Lower value = simpler model.
SIMPLICITY_ORDER = {
    "Régression linéaire": 1,
    "KNN": 2,
    "Régression polynomiale degré 2": 3,
    "Arbre de décision": 4,
    "Random Forest": 5,
}


# ============================================================
# 2. DATA LOADING AND VALIDATION
# ============================================================

def load_dataset() -> pd.DataFrame:
    """Load and validate the prepared dataset."""

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_PATH}\n"
            "Exécutez d'abord preparation.py."
        )

    df = pd.read_csv(DATA_PATH)

    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(
            "Les colonnes du dataset ne correspondent pas au schéma attendu.\n"
            f"Colonnes attendues : {EXPECTED_COLUMNS}\n"
            f"Colonnes trouvées : {list(df.columns)}"
        )

    if len(df) < N_SPLITS:
        raise ValueError(
            f"Le dataset doit contenir au moins {N_SPLITS} observations."
        )

    if df.isna().any().any():
        raise ValueError(
            "Le dataset contient des valeurs manquantes. "
            "Corrigez preparation.py."
        )

    if df.duplicated().any():
        raise ValueError(
            "Le dataset contient des lignes dupliquées. "
            "Supprimez les doublons dans preparation.py."
        )

    for column in NUMERIC_FEATURES + [TARGET]:
        df[column] = pd.to_numeric(df[column], errors="raise")

    for column in CATEGORICAL_FEATURES:
        if not df[column].astype(str).str.strip().ne("").all():
            raise ValueError(
                f"La colonne {column} contient des valeurs vides."
            )

    if (df[TARGET] <= 0).any():
        raise ValueError("Les prix doivent être strictement positifs.")

    if not df["year"].between(1950, date.today().year).all():
        raise ValueError("Certaines années sont invalides.")

    if (df["mileage_km"] < 0).any():
        raise ValueError("Le kilométrage ne peut pas être négatif.")

    if (df["fiscal_power_cv"] <= 0).any():
        raise ValueError("La puissance fiscale doit être positive.")

    return df


# ============================================================
# 3. DATASET SPLITTING
# ============================================================

def split_dataset(df: pd.DataFrame):
    """
    Split the dataset into training and test sets.

    The test set is reserved for evaluation.py.
    It must not be used during model selection.
    """

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


# ============================================================
# 4. PREPROCESSING AND PIPELINES
# ============================================================

def build_pipeline(estimator, numeric_strategy="standard") -> Pipeline:
    """
    Build a preprocessing + regression pipeline.

    Numeric features:
        - StandardScaler
        - MinMaxScaler
        - PolynomialFeatures
        - Passthrough

    Categorical features:
        - OneHotEncoder
    """

    if numeric_strategy == "standard":
        numeric_transformer = StandardScaler()

    elif numeric_strategy == "minmax":
        numeric_transformer = MinMaxScaler()

    elif numeric_strategy == "polynomial":
        numeric_transformer = Pipeline([
            (
                "polynomial",
                PolynomialFeatures(
                    degree=2,
                    include_bias=False,
                ),
            ),
            ("scaler", StandardScaler()),
        ])

    elif numeric_strategy == "passthrough":
        numeric_transformer = "passthrough"

    else:
        raise ValueError(
            f"Stratégie numérique inconnue : {numeric_strategy}"
        )

    preprocessing = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_transformer,
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    return Pipeline([
        ("prep", preprocessing),
        ("model", estimator),
    ])


# ============================================================
# 5. CROSS-VALIDATION
# ============================================================

def make_cv() -> KFold:
    """Create a reproducible 5-fold cross-validation splitter."""

    return KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )


def score_pipeline(name, pipeline, X_train, y_train):
    """Evaluate a pipeline using 5-fold cross-validation."""

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=make_cv(),
        scoring=SCORING,
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )

    return {
        "modele": name,

        "cv_mae_moyenne_dt":
            float(-scores["test_mae"].mean()),

        "cv_mae_ecart_type_dt":
            float(scores["test_mae"].std()),

        "cv_rmse_moyenne_dt":
            float(-scores["test_rmse"].mean()),

        "cv_rmse_ecart_type_dt":
            float(scores["test_rmse"].std()),

        "cv_r2_moyenne":
            float(scores["test_r2"].mean()),

        "cv_r2_ecart_type":
            float(scores["test_r2"].std()),

        "mae_entrainement_moyenne_dt":
            float(-scores["train_mae"].mean()),
    }


# ============================================================
# 6. HYPERPARAMETER OPTIMIZATION
# ============================================================

def run_grid_search(
    pipeline,
    parameter_grid,
    X_train,
    y_train,
):
    """Optimize model hyperparameters using GridSearchCV."""

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring=SCORING,
        refit="mae",
        cv=make_cv(),
        return_train_score=True,
        n_jobs=-1,
        error_score="raise",
    )

    search.fit(X_train, y_train)

    return search


def grid_search_results(name, search):
    """Extract the best cross-validation metrics."""

    results = search.cv_results_
    index = search.best_index_

    return {
        "modele": name,

        "cv_mae_moyenne_dt":
            float(-results["mean_test_mae"][index]),

        "cv_mae_ecart_type_dt":
            float(results["std_test_mae"][index]),

        "cv_rmse_moyenne_dt":
            float(-results["mean_test_rmse"][index]),

        "cv_rmse_ecart_type_dt":
            float(results["std_test_rmse"][index]),

        "cv_r2_moyenne":
            float(results["mean_test_r2"][index]),

        "cv_r2_ecart_type":
            float(results["std_test_r2"][index]),

        "mae_entrainement_moyenne_dt":
            float(-results["mean_train_mae"][index]),
    }


# ============================================================
# 7. RANDOM FOREST DIAGNOSTICS
# ============================================================

def save_rf_grid(search):
    """Save all Random Forest configurations and their CV results."""

    rows = []
    results = search.cv_results_

    for index, parameters in enumerate(results["params"]):
        rows.append({
            "configuration": json.dumps(
                parameters,
                ensure_ascii=False,
                sort_keys=True,
            ),
            "rang_mae": int(results["rank_test_mae"][index]),
            "cv_mae_moyenne_dt": float(
                -results["mean_test_mae"][index]
            ),
            "cv_mae_ecart_type_dt": float(
                results["std_test_mae"][index]
            ),
            "cv_rmse_moyenne_dt": float(
                -results["mean_test_rmse"][index]
            ),
            "cv_r2_moyenne": float(
                results["mean_test_r2"][index]
            ),
        })

    pd.DataFrame(rows).to_csv(
        DATA_DIR / "grille_random_forest.csv",
        index=False,
    )


def save_knn_grid(search):
    """Save each KNN candidate and its training-only CV scores."""

    results = search.cv_results_
    rows = []
    for index, parameters in enumerate(results["params"]):
        rows.append(
            {
                "k": int(parameters["model__n_neighbors"]),
                "rang_mae": int(results["rank_test_mae"][index]),
                "cv_mae_moyenne_dt": float(
                    -results["mean_test_mae"][index]
                ),
                "cv_mae_ecart_type_dt": float(
                    results["std_test_mae"][index]
                ),
                "cv_rmse_moyenne_dt": float(
                    -results["mean_test_rmse"][index]
                ),
                "cv_r2_moyenne": float(
                    results["mean_test_r2"][index]
                ),
            }
        )
    pd.DataFrame(rows).to_csv(
        DATA_DIR / "grille_knn.csv",
        index=False,
    )


def save_rf_importance(search) -> pd.DataFrame:
    """
    Aggregate Random Forest feature importance.

    One-hot encoded features are grouped by their
    original input variable.
    """

    pipeline = search.best_estimator_

    feature_names = (
        pipeline.named_steps["prep"].get_feature_names_out()
    )

    importances = (
        pipeline.named_steps["model"].feature_importances_
    )

    aggregated = {
        feature: 0.0
        for feature in NUMERIC_FEATURES + CATEGORICAL_FEATURES
    }

    for feature_name, importance in zip(
        feature_names,
        importances,
    ):
        original_name = feature_name.split(
            "__",
            maxsplit=1,
        )[-1]

        source = next(
            (
                feature
                for feature in aggregated
                if (
                    original_name == feature
                    or original_name.startswith(f"{feature}_")
                )
            ),
            None,
        )

        if source is None:
            raise ValueError(
                f"Variable non reconnue : {feature_name}"
            )

        aggregated[source] += float(importance)

    importance_df = pd.DataFrame([
        {
            "variable": feature,
            "importance": importance,
        }
        for feature, importance in aggregated.items()
    ]).sort_values(
        "importance",
        ascending=False,
    )

    importance_df.to_csv(
        DATA_DIR / "importance_random_forest.csv",
        index=False,
    )

    return importance_df


# ============================================================
# 8. DATA QUALITY REPORT
# ============================================================

def report_data_quality(df):
    """Display basic dataset statistics and potential outliers."""

    print("\n========== CONTRÔLE DES DONNÉES ==========")

    print(f"Dimensions : {df.shape}")
    print(f"Valeurs manquantes : {df.isna().sum().sum()}")
    print(f"Lignes dupliquées : {df.duplicated().sum()}")

    print("\nStatistiques numériques :")

    print(
        df[NUMERIC_FEATURES + [TARGET]]
        .describe()
        .round(2)
        .to_string()
    )

    print("\nCardinalités catégorielles :")

    print(
        df[CATEGORICAL_FEATURES]
        .nunique()
        .to_string()
    )

    print("\nDétection des valeurs aberrantes (IQR) :")

    for column in [TARGET, "mileage_km", "year"]:

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        count = (
            (df[column] < lower)
            | (df[column] > upper)
        ).sum()

        print(
            f"{column} : {count} observation(s) signalée(s)"
        )


# ============================================================
# 9. LEAVE-ONE-OUT VALIDATION
# ============================================================

def calculate_loo_metrics(
    pipeline,
    X_train,
    y_train,
):
    """
    Calculate Leave-One-Out metrics on training data only.

    Kept for compatibility with the current evaluation.py.
    """

    predictions = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=LeaveOneOut(),
        n_jobs=-1,
    )

    return {
        "mae_dt": float(
            mean_absolute_error(y_train, predictions)
        ),

        "rmse_dt": float(
            np.sqrt(
                mean_squared_error(y_train, predictions)
            )
        ),

        "r2": float(
            r2_score(y_train, predictions)
        ),
    }


# ============================================================
# 10. MODEL SELECTION
# ============================================================

def select_best_model(results):
    """
    Select the simplest model whose CV MAE is within
    one standard deviation of the best model.

    The Dummy Regressor is excluded from deployment selection.
    """

    best_row = results.loc[
        results["cv_mae_moyenne_dt"].idxmin()
    ]

    threshold = (
        best_row["cv_mae_moyenne_dt"]
        + best_row["cv_mae_ecart_type_dt"]
    )

    real_models = results[
        results["modele"] != "Dummy moyenne"
    ]

    eligible = real_models[
        real_models["cv_mae_moyenne_dt"] <= threshold
    ].copy()

    if eligible.empty:
        raise RuntimeError(
            "Aucun modèle valide disponible pour la sélection."
        )

    eligible["complexite"] = eligible["modele"].map(
        SIMPLICITY_ORDER
    )

    selected = eligible.sort_values(
        ["complexite", "cv_mae_moyenne_dt"]
    ).iloc[0]

    return str(selected["modele"]), float(threshold)


# ============================================================
# 11. MODEL CARD
# ============================================================

def create_model_card(
    selected_name,
    selected_pipeline,
    selected_row,
    X_train,
    y_train,
    X_test,
    rf_search,
    rf_oob_r2,
    importance_df,
    loo_metrics,
):
    """Create a JSON file describing the trained model."""

    return {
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

        "numeric_feature_ranges": {
            column: {
                "min": float(X_train[column].min()),
                "max": float(X_train[column].max()),
            }
            for column in NUMERIC_FEATURES
        },

        "training_price_range_dt": [
            float(y_train.min()),
            float(y_train.max()),
        ],

        "categories_seen_in_training": {
            column: sorted(
                X_train[column].astype(str).unique().tolist()
            )
            for column in CATEGORICAL_FEATURES
        },

        "selected_model": selected_name,

        "selected_model_class": type(
            selected_pipeline.named_steps["model"]
        ).__name__,

        "selected_hyperparameters": (
            selected_pipeline.named_steps["model"].get_params(
                deep=False
            )
        ),

        "random_forest_best_hyperparameters": (
            rf_search.best_params_
        ),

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
                "mae_mean_dt": float(
                    selected_row["cv_mae_moyenne_dt"]
                ),
                "mae_std_dt": float(
                    selected_row["cv_mae_ecart_type_dt"]
                ),
                "rmse_mean_dt": float(
                    selected_row["cv_rmse_moyenne_dt"]
                ),
                "rmse_std_dt": float(
                    selected_row["cv_rmse_ecart_type_dt"]
                ),
                "r2_mean": float(
                    selected_row["cv_r2_moyenne"]
                ),
                "r2_std": float(
                    selected_row["cv_r2_ecart_type"]
                ),
                "train_mae_mean_dt": float(
                    selected_row["mae_entrainement_moyenne_dt"]
                ),
            },

            "selected_loo_training": loo_metrics,

            "random_forest_oob_r2": rf_oob_r2,

            "holdout_test": None,
        },

        "random_forest_aggregated_importance": {
            row["variable"]: float(row["importance"])
            for _, row in importance_df.iterrows()
        },

        "known_limits": [
            "Jeu de données de petite taille.",
            "Données collectées à partir d'annonces en ligne.",
            "Les prix sont des prix demandés et non des prix de vente.",
            "Les marques et modèles rares sont peu représentés.",
            "Les performances peuvent évoluer avec le marché.",
        ],

        "model_file": "models/selected_price_pipeline.joblib",
    }


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a saved artifact."""

    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_existing_holdout_baseline():
    """Read the recorded holdout row for history; never recalculate it."""

    results_path = DATA_DIR / "resultats_modeles.csv"
    if not results_path.is_file():
        return None

    results = pd.read_csv(results_path)
    if results.empty or "test_mae_dt" not in results.columns:
        return None

    row = results.iloc[0].to_dict()
    serialized = {}
    for key, value in row.items():
        if pd.isna(value):
            serialized[key] = None
        elif isinstance(value, np.generic):
            serialized[key] = value.item()
        else:
            serialized[key] = value

    evaluation_model_hash = None
    model_card_path = MODELS_DIR / "model_card.json"
    if model_card_path.is_file():
        try:
            with model_card_path.open(encoding="utf-8") as file:
                previous_card = json.load(file)
            candidate_hash = previous_card.get("model_artifact_sha256")
            if (
                isinstance(candidate_hash, str)
                and len(candidate_hash) == 64
                and all(character in "0123456789abcdef" for character in candidate_hash)
            ):
                evaluation_model_hash = candidate_hash
        except (OSError, json.JSONDecodeError):
            evaluation_model_hash = None

    return {
        "source": "data/resultats_modeles.csv",
        "not_rescored": True,
        "evaluation_model_artifact_sha256": evaluation_model_hash,
        "artifact_attribution": (
            "sha256_recorded_in_previous_model_card"
            if evaluation_model_hash is not None
            else "unknown_previous_model_card_hash_unavailable"
        ),
        "metrics_and_protocol": serialized,
    }


# ============================================================
# 12. MAIN EXECUTION
# ============================================================

def main():

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    existing_holdout_baseline = load_existing_holdout_baseline()

    # --------------------------------------------------------
    # A. Load and inspect dataset
    # --------------------------------------------------------

    print("\n========== CHARGEMENT DES DONNÉES ==========")

    df = load_dataset()

    report_data_quality(df)

    # --------------------------------------------------------
    # B. Split dataset
    # --------------------------------------------------------

    X_train, X_test, y_train, _ = split_dataset(df)

    print("\n========== SÉPARATION DES DONNÉES ==========")

    print(f"Dataset total : {len(df)}")
    print(f"Training set : {len(X_train)}")
    print(f"Test set réservé : {len(X_test)}")

    print(
        f"Validation croisée : {N_SPLITS} plis"
    )

    # --------------------------------------------------------
    # C. Define candidate models
    # --------------------------------------------------------

    print("\n========== ENTRAÎNEMENT ET COMPARAISON ==========")

    candidates = {}
    rows = []

    # 1. Dummy baseline

    pipeline = build_pipeline(
        DummyRegressor(strategy="mean"),
        "passthrough",
    )

    candidates["Dummy moyenne"] = pipeline

    rows.append(
        score_pipeline(
            "Dummy moyenne",
            pipeline,
            X_train,
            y_train,
        )
    )

    # 2. Linear Regression

    pipeline = build_pipeline(
        LinearRegression(),
        "standard",
    )

    candidates["Régression linéaire"] = pipeline

    rows.append(
        score_pipeline(
            "Régression linéaire",
            pipeline,
            X_train,
            y_train,
        )
    )

    # 3. Polynomial Regression

    pipeline = build_pipeline(
        LinearRegression(),
        "polynomial",
    )

    candidates["Régression polynomiale degré 2"] = pipeline

    rows.append(
        score_pipeline(
            "Régression polynomiale degré 2",
            pipeline,
            X_train,
            y_train,
        )
    )

    # --------------------------------------------------------
    # D. KNN optimization
    # --------------------------------------------------------

    print("\nOptimisation KNN...")

    knn_search = run_grid_search(
        build_pipeline(
            KNeighborsRegressor(),
            "minmax",
        ),
        KNN_GRID,
        X_train,
        y_train,
    )
    save_knn_grid(knn_search)

    candidates["KNN"] = knn_search.best_estimator_

    rows.append(
        grid_search_results("KNN", knn_search)
    )

    # --------------------------------------------------------
    # E. Decision Tree optimization
    # --------------------------------------------------------

    print("Optimisation Decision Tree...")

    tree_search = run_grid_search(
        build_pipeline(
            DecisionTreeRegressor(
                random_state=RANDOM_STATE
            ),
            "passthrough",
        ),
        TREE_GRID,
        X_train,
        y_train,
    )

    candidates["Arbre de décision"] = tree_search.best_estimator_

    rows.append(
        grid_search_results(
            "Arbre de décision",
            tree_search,
        )
    )

    # --------------------------------------------------------
    # F. Random Forest optimization
    # --------------------------------------------------------

    print("Optimisation Random Forest...")

    rf_pipeline = build_pipeline(
        RandomForestRegressor(
            random_state=RANDOM_STATE,
            bootstrap=True,
            oob_score=True,
            n_jobs=1,
        ),
        "passthrough",
    )

    rf_search = run_grid_search(
        rf_pipeline,
        RF_GRID,
        X_train,
        y_train,
    )

    candidates["Random Forest"] = rf_search.best_estimator_

    rows.append(
        grid_search_results(
            "Random Forest",
            rf_search,
        )
    )

    # Random Forest diagnostics

    save_rf_grid(rf_search)

    importance_df = save_rf_importance(rf_search)

    rf_oob_r2 = float(
        rf_search.best_estimator_
        .named_steps["model"]
        .oob_score_
    )

    # --------------------------------------------------------
    # G. Compare and select final model
    # --------------------------------------------------------

    results = pd.DataFrame(rows)

    selected_name, threshold = select_best_model(results)

    results["retenu"] = (
        results["modele"] == selected_name
    )

    results.to_csv(
        DATA_DIR / "comparaison_cv.csv",
        index=False,
    )

    print("\n========== RÉSULTATS DE VALIDATION CROISÉE ==========")

    print(
        results[
            [
                "modele",
                "cv_mae_moyenne_dt",
                "cv_rmse_moyenne_dt",
                "cv_r2_moyenne",
                "retenu",
            ]
        ].to_string(
            index=False,
            float_format=lambda value: f"{value:.2f}",
        )
    )

    print(f"\nModèle sélectionné : {selected_name}")

    print(
        f"Seuil de sélection MAE : {threshold:.2f} DT"
    )

    # --------------------------------------------------------
    # H. Train final selected model
    # --------------------------------------------------------

    print("\n========== ENTRAÎNEMENT DU MODÈLE FINAL ==========")

    selected_pipeline = candidates[selected_name]

    selected_pipeline.fit(
        X_train,
        y_train,
    )

    # Save trained pipeline

    model_path = (
        MODELS_DIR / "selected_price_pipeline.joblib"
    )

    joblib.dump(
        selected_pipeline,
        model_path,
    )

    print(f"Modèle sauvegardé : {model_path}")

    # --------------------------------------------------------
    # I. LOO validation on training data
    # --------------------------------------------------------

    print("\nCalcul des métriques LOO...")

    loo_metrics = calculate_loo_metrics(
        selected_pipeline,
        X_train,
        y_train,
    )

    print(
        f"MAE LOO : {loo_metrics['mae_dt']:.2f} DT"
    )

    print(
        f"RMSE LOO : {loo_metrics['rmse_dt']:.2f} DT"
    )

    print(
        f"R² LOO : {loo_metrics['r2']:.4f}"
    )

    print(
        f"R² OOB Random Forest : {rf_oob_r2:.4f}"
    )

    # --------------------------------------------------------
    # J. Generate model card
    # --------------------------------------------------------

    selected_row = results[
        results["modele"] == selected_name
    ].iloc[0]

    model_card = create_model_card(
        selected_name=selected_name,
        selected_pipeline=selected_pipeline,
        selected_row=selected_row,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        rf_search=rf_search,
        rf_oob_r2=rf_oob_r2,
        importance_df=importance_df,
        loo_metrics=loo_metrics,
    )
    model_card["model_artifact_sha256"] = sha256_file(model_path)
    model_card["evaluation_criteria"] = load_evaluation_criteria()
    model_card["historical_holdout_baseline"] = existing_holdout_baseline

    model_card_path = MODELS_DIR / "model_card.json"

    with model_card_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            model_card,
            file,
            ensure_ascii=False,
            indent=2,
        )

    # --------------------------------------------------------
    # K. Final summary
    # --------------------------------------------------------

    print("\n========== MODÉLISATION TERMINÉE ==========")

    print(f"Modèle retenu : {selected_name}")

    print(
        f"MAE CV : {selected_row['cv_mae_moyenne_dt']:.2f} DT"
    )

    print(
        f"RMSE CV : {selected_row['cv_rmse_moyenne_dt']:.2f} DT"
    )

    print(
        f"R² CV : {selected_row['cv_r2_moyenne']:.4f}"
    )

    print("\nFichiers générés :")

    print("- models/selected_price_pipeline.joblib")
    print("- models/model_card.json")
    print("- data/comparaison_cv.csv")
    print("- data/grille_knn.csv")
    print("- data/grille_random_forest.csv")
    print("- data/importance_random_forest.csv")

    print("\nLe dataset de test reste réservé à evaluation.py.")


if __name__ == "__main__":
    main()
