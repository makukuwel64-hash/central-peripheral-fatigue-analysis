"""Stage contrasts and within-trial associations."""

from pathlib import Path
import argparse
from itertools import product
import numpy as np
import pandas as pd
from scipy.stats import rankdata, binomtest, wilcoxon, false_discovery_control
from state_pipeline import TrainingState
from data import load

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--out", type=Path, default=Path("results"))
outdir = parser.parse_args().out
outdir.mkdir(parents=True, exist_ok=True)
df = load()
cfg = ["participant", "phase_short", "stage"]
tr = ["participant", "trial_id", "phase_short", "stage"]
R = "response_centroid_lag_r_sec"
A = "response_centroid_lag_angle_sec"
RR = "r_robust_range_kohm"
E = "emg_centroid_sec"
RC = "r_rate_centroid_sec"
AC = "angle_speed_centroid_sec"
D = "duration_sec"
stages = ["Early", "Middle", "Late"]

df[R] = df[RC] - df[E]
df[A] = df[AC] - df[E]
cols = [
    "emg_mdf_20_200_hz",
    "emg_rms_mV",
    RR,
    "angle_speed_p95_deg_s",
    R,
    A,
    "c3_beta_rel_pct",
    "beta_cmc_multitaper",
]
ref = pd.DataFrame(
    product(["ASC", "DESC"], cols, ["Middle-Early", "Late-Middle", "Late-Early"]),
    columns=["phase_short", "column", "comparison"],
)
for k in [R, A, E, RC, AC]:
    df[k + "_pct"] = 100 * df[k] / df[D]
measures = cols + [D, E, RC, AC] + [c + "_pct" for c in [R, A, E, RC, AC]]


def stage(data):
    trial = data.groupby(tr)[measures].median()
    subj = trial.groupby(cfg).median()
    assert len(trial) == 180 and len(subj) == 138 and subj.notna().all().all()
    return trial, subj


def bh(p):
    return false_discovery_control(np.asarray(p), method="bh")


def tests(subj, norm=False):
    rows = []
    for i, row in ref.iterrows():
        ph, c, contrast = row.phase_short, row.column, row.comparison
        if norm and c in [R, A]:
            c += "_pct"
        t = subj.xs(ph, level="phase_short")[c].unstack()
        b, a = contrast.split("-")
        v = (t[b] - t[a]).to_numpy()
        assert len(v) == 23 and np.all(v != 0) and len(np.unique(abs(v))) == len(v)
        test = wilcoxon(v, method="exact", alternative="two-sided")
        seed = 20260912 + i
        draws = (
            np.random.default_rng(seed)
            .choice(v, (5000, len(v)), replace=True)
            .mean(axis=1)
        )
        lo, hi = np.percentile(draws, [2.5, 97.5])
        rows.append(
            dict(
                phase_short=ph,
                column=c,
                comparison=contrast,
                n_subjects=len(v),
                mean_difference=v.mean(),
                ci_low=lo,
                ci_high=hi,
                median_difference=np.median(v),
                positive_subjects=(v > 0).sum(),
                negative_subjects=(v < 0).sum(),
                W=test.statistic,
                p_value=test.pvalue,
                seed=seed,
            )
        )
    ans = pd.DataFrame(rows)
    ans["q_value_bh"] = bh(ans.p_value)
    return ans


orig_t, orig_s = stage(df)

orig_s.to_csv(outdir / "participant_stages.csv")
orig_s.groupby(["phase_short", "stage"]).mean().to_csv(outdir / "stage_means.csv")
for normalized, label in [(False, "seconds"), (True, "normalized")]:
    result = tests(orig_s, normalized)
    result.to_csv(outdir / f"contrasts_{label}.csv", index=False)

d = df.copy()
gkeys = ["subject_id", "trial_id", "phase_short"]
d["X"], d["Y"] = TrainingState().fit_transform(d).T
for m, sub in d.groupby("subject_id"):
    train = d[d.subject_id != m]
    d.loc[sub.index, "X_holdout"] = TrainingState().fit(train).transform(sub)[:, 0]
d[gkeys + ["cycle_index", "cycle_progress", "X", "Y", "X_holdout"]].to_csv(
    outdir / "coordinates.csv", index=False
)


def corr(a, b):
    a = a - a.mean()
    b = b - b.mean()
    length = np.linalg.norm(a) * np.linalg.norm(b)
    if length < 1e-10:
        return np.nan
    v = np.dot(a, b) / length
    return 0.0 if abs(v) < 1e-12 else v


def rho(a, b):
    return corr(rankdata(a), rankdata(b))


def project(a, z):
    return a - z * np.dot(z, a) / np.dot(z, z)


rows = []
for (person, trial, ph), h in d.groupby(gkeys):
    assert np.allclose(h.cycle_progress, np.linspace(0, 1, len(h)))
    g = h
    late = g[g.cycle_index > 2]
    take = np.diff(g.cycle_index) == 1
    z = rankdata(g.cycle_progress)
    z = z - z.mean()
    a = project(rankdata(g.X), z)
    b = project(rankdata(g.Y), z)
    partial = corr(a, b)
    if not np.isfinite(partial):
        assert abs(rho(g.X, g.cycle_progress)) > 1 - 1e-10
    rows.append(
        dict(
            participant=person,
            trial=trial,
            direction=ph,
            n=len(g),
            n_adjacent=take.sum(),
            n_later=len(late),
            XY=rho(g.X, g.Y),
            partial_Z=partial,
            adjacent=rho(np.diff(g.X)[take], np.diff(g.Y)[take]),
            post_Early=rho(late.X, late.Y),
            held_out=rho(g.X_holdout, g.Y),
            XZ=rho(g.X, g.cycle_progress),
            YZ=rho(g.Y, g.cycle_progress),
        )
    )
t = pd.DataFrame(rows)
assert t.n.sum() == 728 and len(t) == 60
metrics = t.columns[6:]
p = t.groupby(["direction", "participant"])[list(metrics)].mean().reset_index()
p["estimable_partial_trials"] = (
    t.groupby(["direction", "participant"]).partial_Z.count().to_numpy()
)
assert len(p) == 46
t.to_csv(outdir / "trial_associations.csv", index=False)
p.to_csv(outdir / "participant_associations.csv", index=False)
out = []
for m in metrics:
    for ph in ["ASC", "DESC"]:
        u = t[t.direction == ph]
        values = p[p.direction == ph][m].dropna().to_numpy()
        n = len(values)
        seed = 20261213
        rng = np.random.default_rng(seed)
        low, hi = np.percentile(
            rng.choice(values, (20000, n), replace=True).mean(axis=1), [2.5, 97.5]
        )
        plus = int((values > 0).sum())
        neg = int((values < 0).sum())
        pval = binomtest(plus, plus + neg).pvalue if m == "XY" else np.nan
        loo = (values.sum() - values) / (n - 1)
        out.append(
            dict(
                metric=m,
                direction=ph,
                n_people=n,
                n_trials=u[m].count(),
                mean=values.mean(),
                ci_low=low,
                ci_high=hi,
                median=np.median(values),
                Q1=np.quantile(values, 0.25),
                Q3=np.quantile(values, 0.75),
                pos=plus,
                neg=neg,
                zero=n - plus - neg,
                sign_P=pval,
                min_LOO=min(loo),
                max_LOO=max(loo),
            )
        )
res = pd.DataFrame(out)
pval = res.loc[res.metric == "XY", "sign_P"]
res.loc[pval.index, "holm_P"] = np.maximum(np.minimum(1, 2 * min(pval)), pval)

res.to_csv(outdir / "association_summary.csv", index=False)
print(res.round(4).to_string(index=False))
