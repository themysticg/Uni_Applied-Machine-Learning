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
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeRegressor

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
NUMERIC = ["House_Size_m2", "Num_Occupants", "HDD_per_30_days", "CDD_per_30_days"]
CATEGORY = "Smart_Plug_Use"
TARGET = "Consumption_kWh_per_30_days"
GROUP = "Household_ID"
SEED = 42


RAW = BASE / "greek_billing_source.csv"


def prepare_data(path):
    """Convert each bill and its degree-day totals to the same 30-day basis."""
    raw = pd.read_csv(RAW)
    print("Source schema")
    raw.info()
    print("Source records / households:", len(raw), raw["House_id"].nunique())
    print("Missing per source column:\n", raw.isna().sum())
    print("Exact duplicates among selected source fields:", raw.duplicated().sum())
    # A missing billed total cannot provide a supervised learning label.
    bills = raw.drop_duplicates().dropna(subset=["Kwhs", "HDD", "CDD"]).copy()
    if (bills["Days"] <= 0).any() or (bills["Kwhs"] < 0).any():
        raise ValueError("Expected positive billing durations and non-negative kWh.")
    scale = 30 / bills["Days"]
    data = pd.DataFrame({
        GROUP: bills["House_id"],
        NUMERIC[0]: bills["Household m2"],
        NUMERIC[1]: bills["Occupants"],
        NUMERIC[2]: bills["HDD"] * scale,
        NUMERIC[3]: bills["CDD"] * scale,
        CATEGORY: bills["Smart Plugs"],
        TARGET: bills["Kwhs"] * scale,
    })
    if data.isna().any().any():
        raise ValueError("A required modelling field is missing.")
    data.to_csv(path, index=False)


def pipeline(regressor):
    # Explicit Rarely reference level makes the linear coefficient interpretable.
    encoding = ColumnTransformer([
        ("equipment", OneHotEncoder(categories=[["Rarely", "Sometimes", "Often or Always"]], drop="first"), [CATEGORY])
    ], remainder="passthrough")
    return make_pipeline(encoding, regressor)


def plot_distributions(train):
    titles = ["Floor area (m²)", "Occupants", "Heating degree-days / 30 d",
              "Cooling degree-days / 30 d", "Reported smart-plug use",
              "Consumption (kWh / 30 d)"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.5), layout="constrained")
    for ax, column, title in zip(axes.flat, train.columns, titles):
        if column == CATEGORY:
            counts = train[column].value_counts().reindex(
                ["Rarely", "Sometimes", "Often or Always"], fill_value=0
            )
            ax.bar(counts.index, counts, color="#16796f")
            ax.tick_params(axis="x", labelsize=8)
        elif column == NUMERIC[1]:
            counts = train[column].value_counts().sort_index()
            ax.bar(counts.index, counts, color="#16796f")
        else:
            ax.hist(train[column], bins=15, color="#16796f", edgecolor="white")
        ax.set(title=title, ylabel="Billing records")
        ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(RESULTS / "distributions.png", dpi=180)
    plt.close(fig)


def plot_diagnostics(observed, fitted):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    low = min(observed.min(), fitted.min())
    high = max(observed.max(), fitted.max())
    left.scatter(observed, fitted, s=8, alpha=.22, color="#16796f")
    left.plot([low, high], [low, high], "--", color="#903c2b")
    left.set(xlabel="Observed (kWh / 30 d)", ylabel="Predicted (kWh / 30 d)")
    right.scatter(fitted, observed - fitted, s=8, alpha=.22, color="#16796f")
    right.axhline(0, linestyle="--", color="#903c2b")
    right.set(xlabel="Predicted (kWh / 30 d)", ylabel="Observed minus predicted (kWh / 30 d)")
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
    # Both holdout and validation keep all bills for a household together.
    groups = data[GROUP]
    features = data[[*NUMERIC, CATEGORY]]
    target = data[TARGET]
    splitter = GroupShuffleSplit(n_splits=1, test_size=.30, random_state=SEED)
    train_index, test_index = next(splitter.split(features, target, groups))
    X_train, X_test = features.iloc[train_index], features.iloc[test_index]
    y_train, y_test = target.iloc[train_index], target.iloc[test_index]
    train_groups, test_groups = groups.iloc[train_index], groups.iloc[test_index]
    assert set(train_groups).isdisjoint(test_groups)
    print("Train bills / households:", len(train_index), train_groups.nunique())
    print("Test bills / households:", len(test_index), test_groups.nunique())
    plot_distributions(X_train.assign(**{TARGET: y_train}))
    folds = GroupKFold(n_splits=5)
    scoring = "neg_root_mean_squared_error"
    models = {
        "Training mean": pipeline(DummyRegressor()),
        "Linear regression": pipeline(LinearRegression()),
        "Default decision tree": pipeline(DecisionTreeRegressor(random_state=SEED)),
    }
    cv = {name: -cross_val_score(model, X_train, y_train, cv=folds, scoring=scoring, groups=train_groups)
          for name, model in models.items()}
    search = GridSearchCV(
        models["Default decision tree"],
        {"decisiontreeregressor__max_depth": [2, 3, 4, 6, None],
         "decisiontreeregressor__min_samples_leaf": [1, 4, 8, 12]},
        cv=folds, scoring=scoring, return_train_score=True,
    )
    search.fit(X_train, y_train, groups=train_groups)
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
    predictions = pd.DataFrame({GROUP: test_groups, "Observed_kWh_per_30_days": y_test})
    records = []
    for name, model in models.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        mse = mean_squared_error(y_test, pred)
        records.append([name, cv[name].mean(), cv[name].std(), mse, np.sqrt(mse),
                        r2_score(y_test, pred)])
    metrics = pd.DataFrame(records, columns=[
        "Model", "CV RMSE (kWh / 30 d)", "CV fold SD (kWh / 30 d)", "Test MSE ((kWh / 30 d)²)",
        "Test RMSE (kWh / 30 d)", "Test R²",
    ])
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    predictions.to_csv(RESULTS / "test_predictions.csv", index_label="row_index")
    print(metrics.to_string(index=False))
    linear = models["Linear regression"][-1]
    print("Linear intercept:", linear.intercept_)
    print("Linear coefficients:", dict(zip(["Smart plugs sometimes", "Smart plugs often or always", *NUMERIC], linear.coef_)))
    residual = y_test - predictions["Linear regression"]
    print("Linear residual mean / quantiles:", residual.mean(), residual.quantile([.025, .975]).to_dict())
    print("Residual by reported smart-plug use\n", residual.groupby(X_test[CATEGORY]).agg(
        count="size", bias="mean", rmse=lambda values: np.sqrt(np.mean(values**2))
    ))
    plot_diagnostics(y_test, predictions["Linear regression"])


if __name__ == "__main__":
    main()
