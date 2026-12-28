from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).parent
FILES = {f.stem: f for f in sorted((ROOT / "data").glob("*.csv"))}
FEATURES = [
    "flow",
    "change_3d",
    "weekly_mean",
    "rain_3d",
    "rain_7d",
    "season_sin",
    "season_cos",
]


def experiment(site):
    d = pd.read_csv(FILES[site], parse_dates=["time"]).set_index("time")
    assert d.index.equals(pd.date_range("2015-01-01", "2025-12-31"))
    q = d.river_discharge
    # Only training years define what counts as unusually high flow.
    cutoff = q.loc[:"2022"].quantile(0.95)
    d["flow"] = q
    d["change_3d"] = q.diff(3)
    d["weekly_mean"] = q.rolling(7).mean()
    d["rain_3d"] = d.precipitation_sum.rolling(3).sum()
    d["rain_7d"] = d.precipitation_sum.rolling(7).sum()
    angle = 2 * np.pi * d.index.dayofyear / 365.25
    d["season_sin"], d["season_cos"] = np.sin(angle), np.cos(angle)
    # Future discharge supplies the answer only. It is excluded from FEATURES.
    d["target_date"] = d.index + pd.Timedelta(days=3)
    d["future_flow"] = q.shift(-3)
    d = d.dropna()
    d["high"] = (d.future_flow > cutoff).astype(int)
    train = d[d.target_date < "2023-01-01"]
    test = d.loc["2023":].copy()
    assert train.target_date.max() < test.index.min()
    models = {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "Decision tree": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=12, random_state=42
        ),
        "Random forest": RandomForestClassifier(
            n_estimators=120, min_samples_leaf=4, random_state=42, n_jobs=2
        ),
    }
    # Persistence assumes today's condition will continue for another three days.
    test["Persistence"] = (test.flow > cutoff).astype(int)
    for name, model in models.items():
        model.fit(train[FEATURES], train.high)
        test[name] = model.predict(test[FEATURES])
    results = []
    for name in ["Persistence", *models]:
        p, r, f, _ = precision_recall_fscore_support(
            test.high, test[name], average="binary", zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(test.high, test[name], labels=[0, 1]).ravel()
        results.append(
            dict(
                Model=name,
                Precision=p,
                Recall=r,
                F1=f,
                Hits=tp,
                Misses=fn,
                False_alarms=fp,
                Correct_negatives=tn,
                Accuracy=(tn + tp) / len(test),
            )
        )
    return (
        test,
        pd.DataFrame(results).set_index("Model"),
        cutoff,
        models,
        train[FEATURES].sample(256, random_state=42),
    )


from math import comb


def explain(model, background, row):
    # Six groups: keep the sine and cosine of calendar position together.
    n = 6
    masks = np.arange(2**n)[:, None]
    use = (masks & (1 << np.array([0, 1, 2, 3, 4, 5, 5]))) != 0
    x = row[FEATURES].to_numpy(dtype=float)
    hybrids = np.where(use[:, None, :], x, background.to_numpy()[None, :, :])
    frame = pd.DataFrame(hybrids.reshape(-1, len(FEATURES)), columns=FEATURES)
    means = model.predict_proba(frame)[:, 1].reshape(2**n, -1).mean(axis=1)
    phi = np.zeros(n)
    for i in range(n):
        for mask in range(2**n):
            bit = 1 << i
            if not mask & bit:
                phi[i] += (means[mask | bit] - means[mask]) / (
                    n * comb(n - 1, mask.bit_count())
                )
    direct = model.predict_proba(pd.DataFrame([x], columns=FEATURES))[0, 1]
    np.testing.assert_allclose(means[0] + phi.sum(), direct, atol=1e-8)
    return means[0], direct, phi


from math import pi
from pathlib import Path

ROOT = Path(__file__).parent
CHAIN = ["Tarbela", "Chashma", "Taunsa", "Guddu", "Sukkur", "Kotri"]
FINAL = "2023–2025"


def study_site(site, observations=False):
    if not observations:
        from xgboost import XGBClassifier

    def read(name):
        d = pd.read_csv(ROOT / "data" / f"{name}.csv", parse_dates=["time"]).set_index(
            "time"
        )
        assert d.index.equals(pd.date_range("2015-01-01", "2025-12-31"))
        assert d[["river_discharge", "precipitation_sum"]].notna().all().all()
        return d

    d = read(site)
    q = d.river_discharge
    rain = d.precipitation_sum
    angle = 2 * pi * d.index.dayofyear / 365.25
    x = pd.DataFrame(
        dict(
            flow=q,
            change=q.diff(3),
            weekly=q.rolling(7).mean(),
            rain3=rain.rolling(3).sum(),
            rain7=rain.rolling(7).sum(),
            sin=np.sin(angle),
            cos=np.cos(angle),
        )
    )
    base = list(x)
    x["rain14"] = rain.rolling(14).sum()
    x["trend14"] = q.diff(14)
    local = list(x)
    groups = {"Original": base, "14-day": local}
    if site != CHAIN[0]:
        up = read(CHAIN[CHAIN.index(site) - 1])
        x["upstream"] = up.river_discharge
        x["up_change"] = up.river_discharge.diff(3)
        x["up_rain"] = up.precipitation_sum.rolling(7).sum()
        groups["14-day + upstream"] = list(x)
    if observations:
        start = pd.Timestamp("2023-01-01")
        target = x.index + pd.Timedelta(days=3)
        cutoff = q.loc[:"2022"].quantile(0.95)
        labels = (q.shift(-3) > cutoff).astype(int)
        test = (x.index >= start) & (target <= pd.Timestamp("2025-12-31"))
        report = pd.DataFrame(index=target[test])
        report["Simulated m³/s"] = q.reindex(report.index)
        report["Cutoff"] = cutoff
        report["Simulated class"] = np.where(
            report["Simulated m³/s"] > cutoff, "High", "Other"
        )
        for col, cols, model in [
            (
                "Logistic + upstream",
                groups["14-day + upstream"],
                make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
            ),
            (
                "Original forest",
                base,
                RandomForestClassifier(
                    n_estimators=120, min_samples_leaf=4, random_state=42, n_jobs=1
                ),
            ),
        ]:
            train = (target < start) & x[cols].notna().all(axis=1)
            model.fit(x.loc[train, cols], labels[train])
            report[col] = np.where(model.predict(x.loc[test, cols]), "High", "Other")
        return report
    future = q.shift(-3)
    target = x.index + pd.Timedelta(days=3)
    result = []
    for year in range(2019, 2024):
        start = pd.Timestamp(year, 1, 1)
        end = pd.Timestamp(2025 if year == 2023 else year, 12, 31)
        cutoff = q[q.index < start].quantile(0.95)
        y = (future > cutoff).astype(int)
        test = (x.index >= start) & (target <= end)
        assert x.loc[test].notna().all().all() and future[test].notna().all()

        def save(model, variant, pred):
            truth = y[test].to_numpy()
            tn, fp, fn, tp = np.bincount(
                2 * truth + np.asarray(pred, dtype=int), minlength=4
            )
            result.append(
                [
                    site,
                    FINAL if year == 2023 else str(year),
                    model,
                    variant,
                    tn,
                    fp,
                    fn,
                    tp,
                    round(cutoff, 3),
                    int(pred[x.index[test].get_loc("2025-08-28")])
                    if year == 2023
                    else -1,
                ]
            )

        save("Persistence", "Original", (q[test] > cutoff).astype(int).to_numpy())
        for variant, cols in groups.items():
            # Preserve the original training rows. Both extended variants use identical rows.
            train = (target < start) & x[cols].notna().all(axis=1)
            assert target[train].max() < x.index[test].min()
            models = {
                "Random forest": RandomForestClassifier(
                    n_estimators=120, min_samples_leaf=4, random_state=42, n_jobs=1
                ),
                "XGBoost": XGBClassifier(
                    n_estimators=100,
                    max_depth=3,
                    learning_rate=0.05,
                    random_state=42,
                    n_jobs=1,
                    tree_method="hist",
                ),
                "Logistic regression": make_pipeline(
                    StandardScaler(), LogisticRegression(max_iter=1000)
                ),
                "Decision tree": DecisionTreeClassifier(
                    max_depth=5, min_samples_leaf=12, random_state=42
                ),
            }
            for name, model in models.items():
                model.fit(x.loc[train, cols], y[train])
                save(name, variant, model.predict(x.loc[test, cols]))
    return result


def rebuild():
    from concurrent.futures import ThreadPoolExecutor

    from threadpoolctl import threadpool_limits

    with threadpool_limits(1), ThreadPoolExecutor(3) as pool:
        rows = [row for group in pool.map(study_site, CHAIN) for row in group]
    return pd.DataFrame(
        rows, columns="Site Period Model Inputs TN FP FN TP Threshold Aug28".split()
    )
