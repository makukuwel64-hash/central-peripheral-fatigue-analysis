"""Regression comparisons for Tables S10 and S11, conditional on fitted predictions."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, friedmanchisquare, spearmanr

MODELS = ["svr_rbf", "polynomial_ridge", "extra_trees"]


def midranks(x, weights):
    # Integer weights count copies of each observation. Assign ties their average rank.
    values, ids = np.unique(x, return_inverse=True)
    counts = np.zeros((len(weights), len(values)))
    np.add.at(counts.T, ids, weights.T)
    return (counts.cumsum(axis=1) - counts / 2 + 0.5)[:, ids]


def rank_correlations(y, predictions, multiplicities, person):
    batches = []
    for start in range(0, len(multiplicities), 512):
        w = multiplicities[start:start + 512, person]
        center = (w.sum(axis=1, keepdims=True) + 1) / 2
        ry = midranks(y, w) - center
        sy = (w * ry**2).sum(axis=1)
        batch = []
        for x in predictions.T:
            rx = midranks(x, w) - center
            batch.append((w * ry * rx).sum(axis=1) / np.sqrt(sy * (w * rx**2).sum(axis=1)))
        batches.append(np.column_stack(batch))
    return np.vstack(batches)


def summarize(x, label):
    lo, hi = np.quantile(x[1:], [0.025, 0.975])
    return {label: x[0], label + "_low": lo, label + "_high": hi}


def run(folder):
    raw = pd.read_csv(folder / "model_predictions.csv", float_precision="round_trip")
    people = sorted(raw.participant.unique())
    n = len(people)
    assert n == 23 and len(raw) == 2184 and set(raw.model) == set(MODELS)
    # Apply the same participant draws to all models and both directions.
    ids = np.random.default_rng(20261215).integers(0, n, (20000, n))
    b = np.vstack([np.ones(n, dtype=int), np.eye(n, dtype=int)[ids].sum(axis=1)])
    results, pairs, omnibus = [], [], []
    for direction in ["ASC", "DESC"]:
        rows = raw[raw.phase_short == direction]
        f = rows.pivot(index=["participant", "trial_id", "cycle_index", "cycle_progress"],
                       columns="model", values="predicted_Z")[MODELS]
        assert f.shape == (364, 3) and f.notna().all().all()
        person = pd.Categorical(f.index.get_level_values(0), categories=people).codes
        y = f.index.get_level_values("cycle_progress").to_numpy()
        errors = f.sub(y, axis=0)
        sq = errors**2
        # Equal trial weights within a person for the participant-level comparison.
        rmse = np.sqrt(sq.groupby(level=[0, 1]).mean().groupby(level=0).mean().to_numpy())
        stat, p = friedmanchisquare(*rmse.T)
        omnibus.append(dict(direction=direction, n=n, chi2=stat, df=2, p=p))
        # Pooled half-cycle metrics, including repetition of all rows of resampled people.
        moments = pd.DataFrame(dict(count=np.ones_like(y), z=y, z2=y**2), index=f.index)
        size, total, total2 = (b @ moments.groupby(level=0).sum().to_numpy()).T
        sse = b @ sq.groupby(level=0).sum().to_numpy()
        r2 = 1 - sse / (total2 - total**2 / size)[:, None]
        rho = rank_correlations(y, f.to_numpy(), b, person)
        for draw in (0, 1, 100, 19999):
            idx = np.repeat(np.arange(len(y)), b[draw, person])
            for j in range(3):
                np.testing.assert_allclose(rho[draw, j], spearmanr(y[idx], f.to_numpy()[idx, j]).statistic)
        scores = dict(MAE=(b @ errors.abs().groupby(level=0).sum().to_numpy()) / size[:, None],
                      RMSE=np.sqrt(sse / size[:, None]), R2=r2, Spearman=rho)
        for j, name in enumerate(MODELS):
            row = dict(direction=direction, model=name)
            for key, table in scores.items():
                row.update(summarize(table[:, j], key))
            results.append(row)
        for i, j in combinations(range(3), 2):
            diff = rmse[:, i] - rmse[:, j]
            wins, valid = int((diff < 0).sum()), int((diff != 0).sum())
            pairs.append(dict(direction=direction, first=MODELS[i], second=MODELS[j],
                              **summarize(b @ diff / n, "delta_RMSE"),
                              **summarize(r2[:, i] - r2[:, j], "delta_R2"),
                              wins=wins, valid=valid, p=binomtest(wins, valid).pvalue))
    paired = pd.DataFrame(pairs)
    order = paired.p.argsort().to_numpy()
    adjusted = np.maximum.accumulate(paired.p.to_numpy()[order] * np.arange(len(pairs), 0, -1))
    paired["p_Holm"] = np.minimum(1, adjusted[order.argsort()])
    pd.DataFrame(results).to_csv(folder / "model_intervals.csv", index=False)
    paired.to_csv(folder / "model_pairs.csv", index=False)
    pd.DataFrame(omnibus).to_csv(folder / "model_friedman.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"),
                        help="Directory containing model_predictions.csv from compare_models.py")
    run(parser.parse_args().out)
