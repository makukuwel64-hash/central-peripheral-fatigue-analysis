"""Read the released table and construct trial-local features."""

from pathlib import Path
import pandas as pd
import numpy as np
from state_pipeline import local_components


def load():
    d = pd.read_csv(
        Path(__file__).resolve().parents[1] / "features" / "half_cycle_features.csv",
        float_precision="round_trip",
    )
    assert set(d.participant) == {f"P{i:02}" for i in range(1, 24)}
    d["subject_id"] = d.participant
    d["sample_id"] = d.participant + "_" + d.trial_id
    d["segment_uid"] = (
        d.sample_id + "_" + d.phase_short + "_" + d.cycle_index.astype(str)
    )
    assert (
        d.segment_uid.is_unique
        and d.sample_id.nunique() == 30
        and d.groupby("phase_short").size().to_dict() == {"ASC": 364, "DESC": 364}
    )
    assert d.groupby("participant").trial_id.nunique().value_counts().to_dict() == {
        1: 16,
        2: 7,
    }
    assert set(d.loc[d.participant == "P12", "trial_id"]) == {"T01"}
    assert not d.isna().any().any() and (d.duration_sec > 0).all()
    for _, g in d.groupby(["sample_id", "phase_short"]):
        np.testing.assert_allclose(g.cycle_progress, np.linspace(0, 1, len(g)))
        assert list(g.cycle_index) == list(range(1, len(g) + 1))
        assert (
            g.stage.tolist() == ["Early"] * 2 + ["Middle"] * (len(g) - 4) + ["Late"] * 2
        )
    return local_components(d)[0].reset_index(drop=True)
