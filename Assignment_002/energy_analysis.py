"""Reproduce the SWE6302 household electricity experiment."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
NUMERIC = ["House_Size_m2", "Num_Occupants", "Avg_Temperature_C", "Num_Appliances"]
CATEGORY = "Energy_Saving"
TARGET = "Monthly_Consumption_kWh"
SEED = 42


RAW = BASE / "kaggle_electricity_consumption_raw.csv"
APPLIANCES = [
    "Air_Conditioners", "Refrigerators", "Washing_Machines", "Televisions",
    "Computers", "Water_Heaters", "Ceiling_Fans",
]


def prepare_data(path):
    """Map Kaggle v1 columns into the assessment schema."""
    raw = pd.read_csv(RAW)
    print("Kaggle source schema and quality checks")
    raw.info()
    print("Raw exact duplicates:", raw.duplicated().sum())
    print("Missing per source column:\n", raw.isna().sum())
    print("Unique household IDs:", raw["House_ID"].nunique())
    if raw["House_ID"].isna().any() or raw["House_ID"].duplicated().any():
        raise ValueError("Expected a unique and present household ID in every source row.")
    data = pd.DataFrame({
        NUMERIC[0]: (raw["House_Area_sqft"] * 0.09290304).round(4),
        NUMERIC[1]: raw["Family_Members"],
        # Kaggle supplies no units or averaging period. Assume Celsius and kWh.
        NUMERIC[2]: raw["Average_Temperature"],
        NUMERIC[3]: raw[APPLIANCES].sum(axis=1, min_count=len(APPLIANCES)),
        # Each home reports LEDs. Solar panel presence is a varying proxy.
        CATEGORY: raw["Solar_Panels"],
        TARGET: raw["Monthly_Electricity_Consumption"],
    })
    if data.isna().any().any() or not data[CATEGORY].isin(["Yes", "No"]).all():
        raise ValueError("Unexpected missing data or solar-panel label in the Kaggle input.")
    data.to_csv(path, index=False)


def pipeline(regressor):
    # Explicit No reference level makes the linear coefficient interpretable.
    encoding = ColumnTransformer([
        ("equipment", OneHotEncoder(categories=[["No", "Yes"]], drop="first"), [CATEGORY])
    ], remainder="passthrough")
    return make_pipeline(encoding, regressor)


def plot_distributions(train):
    titles = ["Floor area (m²)", "Occupants", "Temperature (°C*)", "Appliances",
              "Solar panels (equipment proxy)", "Monthly consumption (kWh*)"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), layout="constrained")
    for ax, column, title in zip(axes.flat, train.columns, titles):
        if column in (CATEGORY, NUMERIC[1], NUMERIC[3]):
            counts = train[column].value_counts().sort_index()
            ax.bar(counts.index, counts, color="#16796f")
        else:
            ax.hist(train[column], bins=25, color="#16796f", edgecolor="white")
        ax.set(title=title, ylabel="Household records")
        ax.spines[["top", "right"]].set_visible(False)
    fig.supxlabel("* Temperature and consumption units assumed from context.", fontsize=10)
    fig.savefig(RESULTS / "distributions.png", dpi=180)
    plt.close(fig)


def plot_diagnostics(observed, fitted):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    low = min(observed.min(), fitted.min())
    high = max(observed.max(), fitted.max())
    left.scatter(observed, fitted, s=8, alpha=.22, color="#16796f")
    left.plot([low, high], [low, high], "--", color="#903c2b")
    left.set(xlabel="Observed (kWh)", ylabel="Predicted (kWh)")
    right.scatter(fitted, observed - fitted, s=8, alpha=.22, color="#16796f")
    right.axhline(0, linestyle="--", color="#903c2b")
    right.set(xlabel="Predicted (kWh)", ylabel="Observed minus predicted (kWh)")
    fig.savefig(RESULTS / "linear_diagnostics.png", dpi=180)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    path = BASE / "energy_consumption_dataset.csv"
    prepare_data(path)
    data = pd.read_csv(path)
    data.info()
    print(data.head(20).to_string(index=False))
    print(data.describe(include="all").to_string())
    print("Missing by column\n", data.isna().sum())
    print("Exact duplicate rows:", data.duplicated().sum())
    X_train, X_test, y_train, y_test = train_test_split(
        data.drop(columns=TARGET), data[TARGET], test_size=.30, random_state=SEED
    )
    plot_distributions(X_train.assign(**{TARGET: y_train}))

    # Compare all candidates on identical training folds before scoring the holdout.
    folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    scoring = "neg_root_mean_squared_error"
    models = {
        "Training mean": pipeline(DummyRegressor()),
        "Linear regression": pipeline(LinearRegression()),
        "Default decision tree": pipeline(DecisionTreeRegressor(random_state=SEED)),
    }
    cv = {name: -cross_val_score(model, X_train, y_train, cv=folds, scoring=scoring)
          for name, model in models.items()}
    search = GridSearchCV(
        models["Default decision tree"],
        {"decisiontreeregressor__max_depth": [4, 8, 12, 16, None],
         "decisiontreeregressor__min_samples_leaf": [1, 5, 15, 30]},
        cv=folds, scoring=scoring, return_train_score=True,
    )
    search.fit(X_train, y_train)
    grid = pd.DataFrame(search.cv_results_).sort_values("rank_test_score", kind="stable")
    grid.to_csv(RESULTS / "tree_grid_search.csv", index=False)
    print("Best tree parameters:", search.best_params_)
    for model in models.values():
        model.fit(X_train, y_train)
    models["Tuned decision tree"] = search.best_estimator_
    cv["Tuned decision tree"] = np.array([
        -search.cv_results_[f"split{i}_test_score"][search.best_index_]
        for i in range(folds.n_splits)
    ])
    predictions = pd.DataFrame({"Observed_kWh": y_test})
    records = []
    for name, model in models.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        mse = mean_squared_error(y_test, pred)
        records.append([name, cv[name].mean(), cv[name].std(), mse, np.sqrt(mse),
                        r2_score(y_test, pred)])
    metrics = pd.DataFrame(records, columns=[
        "Model", "CV RMSE (kWh)", "CV fold SD (kWh)", "Test MSE (kWh²)",
        "Test RMSE (kWh)", "Test R²",
    ])
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    predictions.to_csv(RESULTS / "test_predictions.csv", index_label="row_index")
    print(metrics.to_string(index=False))
    linear = models["Linear regression"][-1]
    print("Linear intercept:", linear.intercept_)
    print("Linear coefficients:", dict(zip([CATEGORY, *NUMERIC], linear.coef_)))
    residual = y_test - predictions["Linear regression"]
    print("Linear residual mean / quantiles:", residual.mean(), residual.quantile([.025, .975]).to_dict())
    print("Residual by solar-panel presence\n", residual.groupby(X_test[CATEGORY]).agg(
        count="size", bias="mean", rmse=lambda values: np.sqrt(np.mean(values**2))
    ))
    plot_diagnostics(y_test, predictions["Linear regression"])


if __name__ == "__main__":
    main()
