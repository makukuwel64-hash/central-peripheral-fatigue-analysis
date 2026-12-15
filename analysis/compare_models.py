"""Nested participant-held-out evaluation of the three X+Y regressors (Table 4)."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR

from data import load
from folds import INNER
from state_pipeline import TrainingState

GRIDS = {
    "polynomial_ridge": dict(degree=[1, 2, 3], alpha=[0.001, 0.01, 0.1, 1.0, 10.0]),
    "svr_rbf": dict(C=[0.1, 1, 10, 100], gamma=["scale", 0.03, 0.1, 0.3],
                    epsilon=[0.01, 0.03, 0.05]),
    "extra_trees": dict(n_estimators=[200], max_depth=[2, 3, None],
                        min_samples_leaf=[1, 2, 4], max_features=[1.0]),
}


def estimator(name, params):
    if name == "polynomial_ridge":
        return make_pipeline(PolynomialFeatures(params["degree"], include_bias=False),
                             StandardScaler(), Ridge(alpha=params["alpha"]))
    if name == "svr_rbf":
        return make_pipeline(StandardScaler(), SVR(kernel="rbf", **params))
    return ExtraTreesRegressor(random_state=20260918, n_jobs=1, **params)


def split(data, held):
    mask = data.participant.isin(held)
    tr, te = data[~mask], data[mask]
    assert set(te.participant) == set(held)
    state = TrainingState().fit(tr)
    # Both directions contribute to training X. Fit each regressor by direction.
    x, v = state.transform(tr), state.transform(te)
    return {direction: (x[tr.phase_short == direction],
                        tr.loc[tr.phase_short == direction, "cycle_progress"].to_numpy(),
                        v[te.phase_short == direction], te[te.phase_short == direction])
            for direction in ("ASC", "DESC")}


def evaluate(data, held):
    parts = INNER[held]
    train = data[data.participant != held]
    assert sorted(sum(parts, [])) == sorted(train.participant.unique())
    folds = [split(train, ids) for ids in parts]
    outer = split(data, [held])
    preds, settings = [], []
    for direction, (x, y, v, test) in outer.items():
        for name, grid in GRIDS.items():
            scores = []
            choices = list(ParameterGrid(grid))
            for params in choices:
                losses = []
                for fold in folds:
                    tx, ty, vx, valid = fold[direction]
                    yhat = estimator(name, params).fit(tx, ty).predict(vx)
                    losses.append(np.sqrt(np.mean((yhat - valid.cycle_progress.to_numpy()) ** 2)))
                scores.append(np.mean(losses))
            best = int(np.argmin(scores))
            model = estimator(name, choices[best]).fit(x, y)
            result = test[["participant", "trial_id", "phase_short", "cycle_index", "cycle_progress"]].copy()
            result["model"] = name
            result["predicted_Z"] = model.predict(v)
            preds.append(result)
            settings.append(dict(participant=held, direction=direction, model=name,
                                 settings=json.dumps(choices[best]), inner_RMSE=scores[best]))
    return pd.concat(preds), pd.DataFrame(settings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    df = load()
    assert set(INNER) == set(df.participant)
    results = Parallel(n_jobs=args.jobs, verbose=5)(
        delayed(evaluate)(df, person) for person in sorted(INNER))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, tables in zip(["model_predictions", "model_parameters"], zip(*results)):
        pd.concat(tables).to_csv(args.out / f"{name}.csv", index=False)
