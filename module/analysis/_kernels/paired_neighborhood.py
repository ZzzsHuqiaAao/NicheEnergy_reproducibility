"""Equal-core patient aggregation and paired neighbourhood tests."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import sparse, stats
from pathlib import Path
SEED=20261011
NPERM=10000
NBOOT=5000
CATS=["B / plasma", "T / NK", "Granulocyte", "Macrophage", "Tumour", "Smooth / stroma", "Other"]


def bh(p):
    p = np.asarray(p, dtype=float)
    assert np.isfinite(p).all()
    order = np.argsort(p)
    result = np.empty(len(p))
    result[order] = np.minimum(1., np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1])
    return result


def paired_tests(first, other, names, nperm=NPERM, nboot=NBOOT):
    first, other = np.asarray(first, float), np.asarray(other, float)
    assert first.shape == other.shape and first.ndim == 2
    assert np.isfinite(first).all() and np.isfinite(other).all()
    delta = first - other
    n = len(delta)
    effect = delta.mean(axis=0)
    signs = np.random.default_rng(SEED).choice([-1., 1.], size=(nperm, n))
    null = signs @ delta / n
    p = (1 + (np.abs(null) >= np.abs(effect)[None, :] - 1e-12).sum(axis=0)) / (nperm + 1)
    indices = np.random.default_rng(SEED + 1).integers(n, size=(nboot, n))
    first_boot = first[indices].mean(axis=1)
    other_boot = other[indices].mean(axis=1)
    delta_boot = first_boot - other_boot
    low, high = np.quantile(delta_boot, [.025, .975], axis=0)
    first_low, first_high = np.quantile(first_boot, [.025, .975], axis=0)
    other_low, other_high = np.quantile(other_boot, [.025, .975], axis=0)
    return pd.DataFrame(dict(feature=names, n=n, S1_mean=first.mean(axis=0), other_mean=other.mean(axis=0), effect=effect, ci_low=low, ci_high=high, p=p, q_family=bh(p), S1_ci_low=first_low, S1_ci_high=first_high, other_ci_low=other_low, other_ci_high=other_high))


def aggregate_pairs(anchors, values, names):
    counts = anchors.assign(S1=anchors.state.eq("S1")).groupby(["sample", "S1"]).size().unstack(fill_value=0).reindex(columns=[False, True], fill_value=0)
    eligible = counts.index[(counts[False] >= 10) & (counts[True] >= 10)]
    frame = pd.DataFrame(values, columns=names)
    for column in ["donor", "sample", "group"]:
        frame[column] = anchors[column].to_numpy()
    frame["S1"] = anchors.state.eq("S1").to_numpy()
    kept = frame.loc[frame["sample"].isin(eligible)]
    core = kept.groupby(["donor", "sample", "S1", "group"], sort=True)[names].mean()
    core["n_anchors"] = kept.groupby(["donor", "sample", "S1", "group"]).size()
    core = core.reset_index()
    patient = core.groupby(["donor", "S1", "group"], sort=True)[names].mean()
    patient["n_eligible_cores"] = core.groupby(["donor", "S1", "group"])["sample"].nunique()
    patient = patient.reset_index()
    donors = sorted(patient.donor.unique(), key=int)
    first = patient.loc[patient.S1].set_index("donor").loc[donors]
    other = patient.loc[~patient.S1].set_index("donor").loc[donors]
    assert np.array_equal(first["group"], other["group"])
    assert np.array_equal(first["n_eligible_cores"], other["n_eligible_cores"])
    delta = first[names] - other[names]
    delta["group"] = first["group"]
    delta["n_eligible_cores"] = first["n_eligible_cores"]
    return counts, eligible, core, patient, first, other, delta.reset_index()


def synthetic_checks():
    rng = np.random.default_rng(137)
    first, other = rng.dirichlet(np.ones(7), 11), rng.dirichlet(np.ones(7), 11)
    tested = paired_tests(first, other, CATS, nperm=137, nboot=251)
    signs = np.random.default_rng(SEED).choice([-1., 1.], size=(137, 11))
    delta = first - other
    explicit = np.array([(delta * sign[:, None]).mean(axis=0) for sign in signs])
    p = (1 + (np.abs(explicit) >= np.abs(delta.mean(axis=0))[None, :] - 1e-12).sum(axis=0)) / 138
    assert np.array_equal(p, tested.p.to_numpy())
    indices = np.random.default_rng(SEED + 1).integers(11, size=(251, 11))
    intervals = np.quantile(np.array([delta[index].mean(axis=0) for index in indices]), [.025, .975], axis=0)
    assert np.allclose(intervals, tested[["ci_low", "ci_high"]].to_numpy().T)
    zero = paired_tests(first, first, CATS, nperm=137, nboot=251)
    assert zero.p.eq(1).all() and np.allclose(zero[["effect", "ci_low", "ci_high"]], 0)
    assert np.allclose(bh([.01, .04, .03, .8]), [.04, .05333333333333334, .05333333333333334, .8])
    anchor = pd.DataFrame(dict(sample=["a"] * 20 + ["b"] * 180, donor=["1"] * 200, group=["CLR"] * 200, state=["S1"] * 10 + ["S2"] * 10 + ["S1"] * 90 + ["S2"] * 90))
    values = np.zeros((200, 2)); values[:10, 0] = 1.; values[10:, 1] = 1.
    _, eligible, _, _, f, o, _ = aggregate_pairs(anchor, values, ["x", "y"])
    assert len(eligible) == 2 and np.allclose(f[["x", "y"]], [[.5, .5]])
    assert np.allclose(o[["x", "y"]], [[0., 1.]])
    return dict(status="PASS", signflip_vs_explicit_137_draws=True, paired_bootstrap_vs_explicit_251_draws=True, exact_zero_difference_p1=True, BH_known_example=True, unequal_core_size_equal_weight=True)
