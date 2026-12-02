
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd.read_csv("data/dataset_prepare.csv")

X = df.drop("price_dt", axis=1)
y = df["price_dt"]

categorical_features = [
    "brand",
    "model",
    "fuel",
    "transmission",
    "drivetrain"
]

numerical_features = [
    "year",
    "mileage_km",
    "fiscal_power_cv"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numerical_features
        ),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)

print("Nombre de lignes d'entrainement :", len(X_train))
print("Nombre de lignes de test :", len(X_test))

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=300,
        max_depth=5,
        min_samples_leaf=2,
        random_state=42
    )
}

results = []

for name, model in models.items():

    pipeline = Pipeline([
        ("preparation", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    results.append({
        "Modele": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    print("\n==========", name, "==========")
    print("MAE :", round(mae, 2), "DT")
    print("RMSE :", round(rmse, 2), "DT")
    print("R2 :", round(r2, 4))

results_df = pd.DataFrame(results)

results_df.to_csv(
    "data/resultats_modeles.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n========== COMPARAISON DES MODELES ==========")
print(results_df.to_string(index=False))

print("\nResultats enregistres avec succes !")
