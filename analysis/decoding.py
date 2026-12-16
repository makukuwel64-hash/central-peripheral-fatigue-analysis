"""Nested leave-one-participant-out RBF-SVR and trial-level controls."""

from pathlib import Path
import argparse
from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVR
from state_pipeline import TrainingState, subject_trial_weights, COMPONENTS
from folds import INNER
from data import load

SEED = 20261208
GRID = list(
    ParameterGrid(
        dict(
            C=[0.1, 1.0, 10.0, 100.0],
            gamma=["scale", 0.03, 0.1, 0.3],
            epsilon=[0.01, 0.03, 0.05],
        )
    )
)
VARIANTS = {
    "X": [0],
    "Y": [1],
    "X+Y": [0, 1],
    "MDF": [2],
    "RMS": [3],
    "R": [4],
    "EMG PC1": [5],
    "MDF+RMS": [2, 3],
}


def make_model(params):
    return make_pipeline(StandardScaler(), SVR(kernel="rbf", **params))


def coordinates(train, valid):
    state = TrainingState().fit(train)
    train_raw, valid_raw = train[COMPONENTS].to_numpy(), valid[COMPONENTS].to_numpy()
    train_scaled = (train_raw - state.centers_) / state.scales_
    valid_scaled = (valid_raw - state.centers_) / state.scales_
    # Refit participant-balanced PC1 using only the two retained sEMG components.
    # The third component cannot affect the weights, scaling or covariance here.
    emg_centered = train_scaled[:, :2] - state.pca_mean_[:2]
    weights = subject_trial_weights(train)
    covariance = (emg_centered * weights[:, None]).T @ emg_centered
    loading = np.linalg.eigh(covariance)[1][:, -1]
    if loading.sum() < 0:
        loading = -loading

    def assemble(scaled, frame):
        pc = (scaled[:, :2] - state.pca_mean_[:2]) @ loading
        return np.column_stack([state.transform(frame), scaled, pc])

    return assemble(train_scaled, train), assemble(valid_scaled, valid)


def make_block(frame, matrix, phase):
    mask = frame.phase_short.eq(phase).to_numpy()
    data = frame.loc[mask]
    return (
        matrix[mask],
        data.cycle_progress.to_numpy(),
        data.cycle_index.to_numpy(),
        data.subject_id.to_numpy(),
        data.sample_id.to_numpy(),
        data.segment_uid.to_numpy(),
        data.index.to_numpy(),
    )


def fit_predict(outer, inner, feature_indices, grid, later_only=False):

    cache = []
    for train, valid in inner:
        tr = train[2] > 2 if later_only else np.ones(len(train[1]), bool)
        va = valid[2] > 2 if later_only else np.ones(len(valid[1]), bool)
        cache.append(
            (
                train[0][tr][:, feature_indices],
                train[1][tr],
                valid[0][va][:, feature_indices],
                valid[1][va],
            )
        )

    def cv_score(p):
        errors = []
        for x, y, v, z in cache:
            model = make_model(p).fit(x, y)
            errors.append(np.sqrt(np.mean((model.predict(v) - z) ** 2)))
        return np.mean(errors)

    scores = [cv_score(p) for p in grid]
    best = int(np.argmin(scores))
    train, test = outer
    tr = train[2] > 2 if later_only else np.ones(len(train[1]), bool)
    model = make_model(grid[best]).fit(train[0][tr][:, feature_indices], train[1][tr])
    return model.predict(test[0][:, feature_indices]), grid[best], scores[best]


def apply_input(block, vector):
    x = block[0].copy()
    x[:, 1] = vector[block[6]]
    return (x, *block[1:])


def ar1_parameters(train):
    y = train[0][:, 1]
    lag, lead = [], []
    for group in np.unique(train[4]):
        sequence = y[train[4] == group]
        centered = sequence - sequence.mean()
        lag.extend(centered[:-1])
        lead.extend(centered[1:])
    denominator = np.linalg.norm(lag) * np.linalg.norm(lead)
    rho = (
        float(np.clip(np.dot(lag, lead) / denominator, -0.95, 0.95))
        if denominator
        else 0.0
    )
    sigma = max(float(np.std(y)), 1e-12)
    return rho, sigma


def ar1_pair(train, valid, innovations):
    rho, sigma = ar1_parameters(train)
    updated = []
    for block in (train, valid):
        matrix = block[0].copy()
        for trial in np.unique(block[4]):
            mask = block[4] == trial
            draws = innovations[block[6][mask]]
            y = draws.copy()
            scale = np.sqrt(1 - rho * rho)
            for i in range(1, len(draws)):
                y[i] = rho * y[i - 1] + scale * draws[i]
            matrix[mask, 1] = sigma * (y - np.median(y[:2]))
        updated.append((matrix, *block[1:]))
    return tuple(updated), rho, sigma


def metrics(frame):
    y = frame.Z.to_numpy()
    p = frame.Z_hat.to_numpy()
    err = p - y
    scale = np.sum((y - y.mean()) ** 2)
    # Z and the training-mean baseline are on the unit scale. Roundoff
    # between folds must not turn a constant into distinct ranks.
    tol = 32 * np.finfo(float).eps
    rank = spearmanr(y, p).statistic if np.ptp(p) > tol and np.ptp(y) > tol else np.nan
    return {
        "halfcycles": len(y),
        "MAE": np.mean(abs(err)),
        "RMSE": np.sqrt(np.mean(err**2)),
        "R2": 1 - np.sum(err**2) / scale if scale > 0 else np.nan,
        "Spearman": rank,
    }


def participant_errors(frame, keys):
    fields = keys + ["participant", "trial"]
    values = frame.assign(sq=(frame.Z_hat - frame.Z) ** 2).groupby(fields).sq.mean()
    return (
        values.groupby(level=list(range(len(keys) + 1)))
        .mean()
        .pow(0.5)
        .rename("participant_RMSE")
        .reset_index()
    )


def write_csv(out, frame, name):
    frame.to_csv(
        out / (name + ".csv"), encoding="utf-8-sig", index=False, float_format="%.16g"
    )


def score_real(out, predictions):
    keys = ["design", "direction", "model", "input", "training"]
    records = []
    trials = []
    subjects = []
    for scope, data in [
        ("All stages", predictions),
        ("Middle+Late", predictions[predictions.cycle.gt(2)]),
    ]:
        data = data[~(data.training.eq("Middle+Late") & (scope == "All stages"))]
        subject = participant_errors(data, keys)
        subject["evaluation"] = scope
        subjects.append(subject)
        grouped = subject.groupby(keys).participant_RMSE.mean()
        for key, block in data.groupby(keys, sort=False):
            tags = dict(zip(keys, key))
            tags["evaluation"] = scope
            records.append(
                {
                    **tags,
                    "n_trials": block[["participant", "trial"]]
                    .drop_duplicates()
                    .shape[0],
                    "n_participants": block.participant.nunique(),
                    "subject_equal_RMSE": grouped.loc[key],
                    **metrics(block),
                }
            )
            for (person, trial), g in block.groupby(["participant", "trial"]):
                trials.append(
                    {**tags, "participant": person, "trial": trial, **metrics(g)}
                )
    summary = pd.DataFrame(records)
    individual = pd.concat(subjects, ignore_index=True)
    trial_scores = pd.DataFrame(trials)
    write_csv(out, summary, "metrics")
    write_csv(out, trial_scores, "trial_scores")
    write_csv(out, individual, "participant_errors")
    return summary, individual, trial_scores


def paired_test(out, individual):
    all_data = individual[
        individual.training.eq("All stages")
        & individual.evaluation.eq("All stages")
        & individual.model.eq("RBF-SVR")
        & individual.input.isin(["X", "X+Y"])
    ]
    rows = []
    for (design, phase), block in all_data.groupby(["design", "direction"]):
        wide = block.pivot(
            index="participant", columns="input", values="participant_RMSE"
        )
        d = (wide["X"] - wide["X+Y"]).to_numpy()
        improved = int((d > 0).sum())
        worse = int((d < 0).sum())
        n = len(d)
        inds = np.random.default_rng(SEED).integers(n, size=(20000, n))
        lo, hi = np.quantile(d[inds].mean(axis=1), [0.025, 0.975])
        p = (
            binomtest(improved, improved + worse, 0.5).pvalue
            if improved + worse
            else 1.0
        )
        rows.append(
            {
                "design": design,
                "direction": phase,
                "participants": n,
                "improved": improved,
                "worse": worse,
                "equal": n - improved - worse,
                "mean_X_minus_XY": d.mean(),
                "lower_95": lo,
                "upper_95": hi,
                "p_exact_sign": p,
            }
        )
    result = pd.DataFrame(rows)
    for _, group in result.groupby("design"):
        labels = group.p_exact_sign.sort_values().index
        result.loc[labels, "p_Holm"] = np.minimum(
            1,
            np.maximum.accumulate(
                result.loc[labels, "p_exact_sign"].to_numpy()
                * np.arange(len(labels), 0, -1)
            ),
        )
    write_csv(out, result, "paired_test")
    return result


def summarize_null(out, null, observed):
    keys = ["design", "direction", "input", "draw"]
    avg = (
        participant_errors(null, keys)
        .groupby(keys)
        .participant_RMSE.mean()
        .rename("subject_equal_RMSE")
    )
    scores = []
    for key, group in null.groupby(keys):
        y = group.Z.to_numpy()
        err = group.Z_hat.to_numpy() - y
        scores.append(
            {
                **dict(zip(keys, key)),
                "pooled_R2": 1 - np.sum(err**2) / np.sum((y - y.mean()) ** 2),
                "subject_equal_RMSE": avg.loc[key],
            }
        )
    frame = pd.DataFrame(scores)
    write_csv(out, frame, "null_draws")
    rows = []
    xy = observed[
        observed.input.eq("X+Y")
        & observed.training.eq("All stages")
        & observed.evaluation.eq("All stages")
    ]
    for key, group in frame.groupby(keys[:-1]):
        design, phase, _ = key
        g = xy[xy.design.eq(design) & xy.direction.eq(phase)].iloc[0]
        vals = group.subject_equal_RMSE
        lo, med, hi = np.quantile(vals, [0.025, 0.5, 0.975])
        rows.append(
            {
                **dict(zip(keys[:-1], key)),
                "draws": len(vals),
                "true_XY_RMSE": g.subject_equal_RMSE,
                "null_median_RMSE": med,
                "null_q025_RMSE": lo,
                "null_q975_RMSE": hi,
                "null_median_R2": group.pooled_R2.median(),
                "fraction_null_at_least_as_good": (vals <= g.subject_equal_RMSE).mean(),
            }
        )
    s = pd.DataFrame(rows)
    write_csv(out, s, "null_summary")
    return s


def permutation_effect(estimator, x, z, column):
    """Exactly average over the marginal donor of each row under uniform permutation."""
    baseline = estimator.predict(x)
    perturbed = np.repeat(x[:, None, :], len(x), axis=1)
    perturbed[:, :, column] = x[None, :, column]
    predictions = estimator.predict(perturbed.reshape(-1, x.shape[1])).reshape(
        len(x), len(x)
    )
    np.testing.assert_allclose(np.diag(predictions), baseline, rtol=0, atol=1e-10)
    delta = np.abs(predictions - z[:, None]).mean() - np.abs(baseline - z).mean()
    sensitivity = np.abs(predictions - baseline[:, None]).mean()
    return delta, sensitivity


def fold(person, d, draws):
    others = d[d.subject_id != person]
    test = d[d.subject_id == person]
    assert sorted(sum(INNER[person], [])) == sorted(others.subject_id.unique())
    pairs = [(others, test)]
    for validation in INNER[person]:
        mask = others.subject_id.isin(validation)
        pairs.append((others[~mask], others[mask]))
    predictions = []
    params = []
    controls = []
    effects = []
    for later in [False, True]:
        blocks = {ph: [] for ph in ["ASC", "DESC"]}
        for tr, va in pairs:
            if later:
                tr = tr[tr.cycle_index > 2]
                va = va[va.cycle_index > 2]
            tx, vx = coordinates(tr, va)
            for ph in blocks:
                blocks[ph].append((make_block(tr, tx, ph), make_block(va, vx, ph)))
        for ph, (outer, *inner) in blocks.items():
            train, held = outer
            label = "Middle+Late" if later else "All stages"

            def frame(y, name, model="RBF-SVR"):
                return pd.DataFrame(
                    dict(
                        design="LOSO",
                        participant=person,
                        trial=d.loc[held[6], "trial_id"].to_numpy(),
                        direction=ph,
                        cycle=held[2],
                        training=label,
                        model=model,
                        input=name,
                        Z=held[1],
                        Z_hat=y,
                    )
                )

            if not later:
                predictions.append(frame(train[1].mean(), "Training mean", "Constant"))
            for name, idx in VARIANTS.items():
                if later and name not in ["X", "Y", "X+Y"]:
                    continue
                pred, hp, cv = fit_predict(outer, inner, idx, GRID)
                params.append(
                    dict(
                        person=person,
                        phase=ph,
                        input=name,
                        training=label,
                        inner_RMSE=cv,
                        **hp
                    )
                )
                predictions.append(frame(pred, name))
                if later or name != "X+Y":
                    continue

                def evaluate(t, v, condition, draw):
                    reg = make_model(hp).fit(t[0][:, :2], t[1])
                    x = v[0][:, :2]
                    if draw:
                        controls.append(
                            frame(reg.predict(x), "X+" + condition).assign(draw=draw)
                        )
                    for trial in np.unique(v[4]):
                        m = v[4] == trial
                        for feature, col in (
                            [("Y", 1)] if draw else [("X", 0), ("Y", 1)]
                        ):
                            delta, absolute = permutation_effect(
                                reg, x[m], v[1][m], col
                            )
                            effects.append(
                                (
                                    ph,
                                    person,
                                    trial,
                                    condition,
                                    draw,
                                    feature,
                                    delta,
                                    absolute,
                                )
                            )

                evaluate(train, held, "Observed", 0)
                for j, (shuffled, innovations) in enumerate(draws, 1):
                    evaluate(
                        apply_input(train, shuffled),
                        apply_input(held, shuffled),
                        "Shuffled Y",
                        j,
                    )
                    synth, _, _ = ar1_pair(train, held, innovations)
                    evaluate(*synth, "AR(1)", j)
    return (
        pd.concat(predictions),
        params,
        pd.concat(controls) if controls else None,
        effects,
    )


def run(out, jobs, n):
    d = load()
    rng = np.random.default_rng(SEED)
    draws = []
    groups = list(d.groupby(["sample_id", "phase_short"], sort=False).indices.values())
    for _ in range(n):
        z = d.CMC_response.to_numpy().copy()
        for group in groups:
            z[group] = rng.permutation(z[group])
        draws.append((z, rng.standard_normal(len(z))))
    work = Parallel(n_jobs=jobs, verbose=5)(
        delayed(fold)(person, d, draws) for person in sorted(INNER)
    )
    out.mkdir(parents=True, exist_ok=True)
    predictions = pd.concat([v[0] for v in work])
    write_csv(out, predictions, "predictions")
    write_csv(out, pd.DataFrame([row for v in work for row in v[1]]), "tuning")
    summary, indiv, _ = score_real(out, predictions)
    print(paired_test(out, indiv))
    rows = []
    for key, g in predictions.groupby(
        ["participant", "direction", "input", "training"]
    ):
        rows.append(
            dict(zip(["participant", "direction", "input", "training"], key))
            | metrics(g)
        )
    write_csv(out, pd.DataFrame(rows), "participant_scores")
    if n:
        print(summarize_null(out, pd.concat([v[2] for v in work]), summary))
    ef = pd.DataFrame(
        [row for v in work for row in v[3]],
        columns="direction participant trial condition draw feature delta_mae absolute_change_z".split(),
    )
    keys = ["direction", "condition", "feature"]
    ef = ef.groupby(keys + ["draw", "participant"], as_index=False)[
        ["delta_mae", "absolute_change_z"]
    ].mean()
    ids = np.random.default_rng(20261209).integers(23, size=(20000, 23))
    rows = []
    for key, g in ef.groupby(keys):
        for m in ["delta_mae", "absolute_change_z"]:
            if key[1] == "Observed":
                vals = g.sort_values("participant")[m].to_numpy()
                point = vals.mean()
                samples = vals[ids].mean(axis=1)
            else:
                samples = g.groupby("draw")[m].mean().to_numpy()
                point = np.median(samples)
            lo, hi = np.quantile(samples, [0.025, 0.975])
            rows.append(
                dict(zip(keys, key)) | dict(metric=m, estimate=point, low=lo, high=hi)
            )
    write_csv(out, pd.DataFrame(rows), "permutation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--draws", type=int, default=199)
    args = parser.parse_args()
    run(args.out, args.jobs, args.draws)
