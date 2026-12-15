"""CMC threshold crossings, repeatability and optional signal-level shift test."""

import argparse, itertools
from pathlib import Path
from scipy import signal, stats
import pandas as pd
import numpy as np
from data import load

NPERSEG, STEP, NFFT, FS = 256, 128, 2048, 1000.0
DRAWS = 9999
SEED = 20261208

WINDOW = signal.windows.hann(NPERSEG, sym=False)
OVERLAP = np.dot(WINDOW[:-STEP], WINDOW[STEP:]) / np.dot(WINDOW, WINDOW)
FREQ = np.fft.rfftfreq(NFFT, 1 / FS)
BETA = (FREQ >= 13) & (FREQ <= 30)


def summarize_beta(eeg_fft, emg_fft, k):
    pxx = np.mean(np.abs(eeg_fft) ** 2, axis=-2)
    pyy = np.mean(np.abs(emg_fft) ** 2, axis=-2)
    pxy = np.mean(eeg_fft.conj() * emg_fft, axis=-2)
    denominator = pxx * pyy
    coherence = np.divide(
        np.abs(pxy) ** 2, denominator, out=np.zeros_like(pyy), where=denominator > 0
    )
    coherence = coherence.clip(0, 1)
    cmc = np.clip((coherence - 1 / k) / (1 - 1 / k), 0, 1).mean(axis=-1)
    above = (coherence > 1 - 0.05 ** (1 / (k - 1))).mean(axis=-1)
    return cmc, above


def shifted_cmc(eeg, emg, valid, use_mask, offsets, lags):
    index = np.arange(0, len(eeg) - NPERSEG + 1, STEP)[:, None] + np.arange(NPERSEG)
    keep = valid[index].all(axis=1) if use_mask else np.ones(len(index), dtype=bool)
    retained = np.flatnonzero(keep)
    if len(retained) < 2:
        return None
    if use_mask and not valid.all():
        t = np.arange(len(eeg), dtype=float)
        eeg = eeg - np.polyval(np.polyfit(t[valid], eeg[valid], 1), t)
    else:
        eeg = signal.detrend(eeg, type="linear")
    emg = signal.detrend(emg, type="linear")
    eeg_fft = np.fft.rfft(eeg[index[keep]] * WINDOW, n=NFFT)[:, BETA]
    emg_fft = np.fft.rfft(emg[index] * WINDOW, n=NFFT)[:, BETA]
    k = len(retained) / (
        1 + 2 * (np.diff(retained) == 1).sum() * OVERLAP**2 / len(retained)
    )
    # Shift the intact EMG windows as a sequence. Every FFT uses contiguous signal.
    # EEG windows and their overlap correction are the same for every lag.
    real, fraction = summarize_beta(eeg_fft, emg_fft[keep], k)
    order = (offsets[:, None] + retained) % len(index)
    all_cmc, all_fraction = summarize_beta(eeg_fft, emg_fft[order], k)
    return real, fraction, all_cmc[lags], all_fraction[lags], k


def p_upper(observed, null):
    return (np.sum(null >= observed) + 1) / (len(null) + 1)


def adjusted(p, method):
    p = np.asarray(p, float)
    order = np.argsort(p)
    n = len(p)
    ordered = p[order]
    if method == "holm":
        corrected = np.maximum.accumulate(ordered * np.arange(n, 0, -1))
    else:
        corrected = np.minimum.accumulate((ordered * n / np.arange(1, n + 1))[::-1])[
            ::-1
        ]
    out = np.empty(n)
    out[order] = corrected.clip(0, 1)
    return out


def weighted_by_participant(values, subjects):
    return np.stack(
        [values[subjects == s].mean(axis=0) for s in np.unique(subjects)]
    ).mean(axis=0)


def spearman_exact(x, y):
    a, b = stats.rankdata(x), stats.rankdata(y)
    a -= a.mean()
    b -= b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    if not denominator:
        return np.nan, np.nan
    rho = np.dot(a, b) / denominator
    permuted = np.asarray(list(itertools.permutations(b)))
    p = np.mean(np.abs(permuted @ a / denominator) >= abs(rho) - 1e-12)
    return rho, p


def shifted_trajectories(data, signals, out):
    """Optional. Each npz holds aligned 1-kHz EEG and EMG for one half-cycle."""
    rng = np.random.default_rng(SEED)
    curves = []
    for (person, trial, direction), g in data.groupby(
        ["participant", "trial_id", "phase_short"]
    ):
        samples = []
        for row in g.itertuples():
            with np.load(
                signals / (row.segment_uid + ".npz"), allow_pickle=False
            ) as arrays:
                eeg, emg = arrays["eeg"], arrays["emg"]
            n = 1 + (len(eeg) - NPERSEG) // STEP
            assert n >= 3 and eeg.shape == emg.shape and eeg.ndim == 1
            step = 1 if n < 4 else 2
            offsets = np.arange(step, n - step + 1)
            draws = rng.integers(0, len(offsets), DRAWS)
            real, frac, null, _, _ = shifted_cmc(eeg, emg, None, False, offsets, draws)
            np.testing.assert_allclose(
                [real, frac],
                [row.beta_cmc_mean_debiased, row.legacy_fraction_beta_above95],
                atol=1e-10,
            )
            samples.append(np.r_[real, null])
        fisher = np.arctanh(np.sqrt(np.clip(samples, 0, 0.999999)))
        y = fisher - np.median(fisher[:2], axis=0)
        curves.append((person, direction, np.sqrt(np.mean(y[2:] ** 2, axis=0))))
    rows = []
    for ph in ["ASC", "DESC"]:
        subset = [c for c in curves if c[1] == ph]
        whole = weighted_by_participant(
            np.stack([c[2] for c in subset]), np.array([c[0] for c in subset])
        )
        lo, med, hi = np.quantile(whole[1:], [0.025, 0.5, 0.975])
        rows.append(
            dict(
                direction=ph,
                observed=whole[0],
                lower=lo,
                median=med,
                upper=hi,
                p=p_upper(whole[0], whole[1:]),
            )
        )
    summary = pd.DataFrame(rows)
    summary["p_holm"] = adjusted(summary.p, "holm")
    summary.to_csv(out / "cmc_shifts.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--signals", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    data = load()
    hits = []
    for (ph, stage), group in data.groupby(["phase_short", "stage"]):
        hit = group.legacy_fraction_beta_above95 > 0
        people = hit.groupby(group.participant).any()
        hits.append(
            dict(
                direction=ph,
                stage=stage,
                above=hit.sum(),
                total=len(hit),
                percent=100 * hit.mean(),
                people=people.sum(),
                participants=len(people),
                participant_percent=100 * people.mean(),
            )
        )
    pd.DataFrame(hits).to_csv(out / "cmc_detection.csv", index=False)
    rows = []
    for ph, g in data.groupby("phase_short"):
        changes = []
        shapes = []
        for person, h in g.groupby("participant"):
            trials = list(h.groupby("trial_id"))
            if len(trials) != 2:
                continue
            change = []
            curves = []
            for _, block in trials:
                y = block.CMC_response.to_numpy()
                change.append(y[-2:].mean())
                curves.append(
                    np.interp(np.linspace(0.2, 1, 21), block.cycle_progress, y)
                )
            changes.append(change)
            shapes.append(stats.spearmanr(*curves).statistic)
        x, y = np.array(changes).T
        rho, p = spearman_exact(x, y)
        rows.append(
            dict(
                direction=ph,
                pairs=len(x),
                agree=sum(np.sign(x) == np.sign(y)),
                rho=rho,
                p=p,
                median_shape=np.median(shapes),
                median_abs_diff=np.median(abs(x - y)),
            )
        )
    summary = pd.DataFrame(rows)
    summary["p_holm"] = adjusted(summary.p, "holm")
    summary.to_csv(out / "cmc_repeat.csv", index=False)
    print(summary)
    if args.signals:
        shifted_trajectories(data, args.signals, out)


if __name__ == "__main__":
    main()
