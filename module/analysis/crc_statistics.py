"""Patient-level reconstruction of Figure 6, Supplementary Fig. 23 and Supplementary Table 1."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import false_discovery_control, mannwhitneyu, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, average_precision_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from ._kernels.paired_neighborhood import CATS, paired_tests
from ._kernels.protein_statistics import paired_stats
from ._kernels.state_statistics import tumor_state_tests

SOURCE = Path(__file__).resolve().parent / "source_data"
CRC = SOURCE / "crc"
DATA = CRC / "figure6"
SEEDS = tuple(range(10))
COMPOSITION_SEEDS = (0, 1, 2)
PRIMARY = 20
TABLE_CUTOFFS = (10, 15, 20, 25)
PROTEINS = ["PD-L1", "Ki67", "EGFR", "beta-catenin"]


def read(name, root=DATA, **kwargs):
    return pd.read_csv(root / name, float_precision="round_trip", **kwargs)


def check(frame, reference, keys, columns, atol=1e-10):
    x, y = (t.set_index(keys).sort_index() for t in (frame, reference))
    assert x.index.is_unique and x.index.equals(y.index), keys
    np.testing.assert_allclose(x[columns], y[columns], rtol=0, atol=atol)


def representative_cores():
    core = read("all_core_selection.csv").set_index("core")
    core["group"] = core.patient.map(read("a_cohort.csv").set_index("patient").group)
    distance = pd.Series(0., index=core.index)
    for filename in ("core_broad_celltype_fractions.csv", "core_reference_niche_fractions.csv"):
        table = read(filename, index_col="core").loc[core.index]
        by_patient = table.groupby([core.group, core.patient]).mean()
        centers = by_patient.groupby(level=0).mean().loc[core.group].to_numpy()
        distance += .25 * ((np.sqrt(table) - np.sqrt(centers)) ** 2).sum(axis=1)
    inclusion = read("d_inclusion.csv").set_index("core").loc[core.index]
    np.testing.assert_array_equal(core.n_frozen_anchors, inclusion.n_ge20)
    eligible = core.n_cells.ge(500) & inclusion.n_ge20.ge(20)
    np.testing.assert_array_equal(eligible, core.eligible)
    chosen = distance[eligible].sort_index().groupby(core.group).idxmin()
    np.testing.assert_allclose(distance, core.selection_distance, atol=1e-12)
    assert set(chosen) == set(core.index[core.selected])
    return chosen


def predict_lopo(features, y):
    probabilities = []
    for test in range(len(y)):
        train = np.arange(len(y)) != test
        scaler = StandardScaler().fit(features[train])
        model = LogisticRegression(C=1, solver="liblinear", random_state=0, max_iter=5000, tol=1e-10)
        model.fit(scaler.transform(features[train]), y[train])
        probabilities.append(model.predict_proba(scaler.transform(features[[test]]))[0, 1])
    return np.array(probabilities)


def comparator_scores(patients, y):
    """TrimNN core-level refits and functional CN prediction with saved outer-fold coefficients."""
    with np.load(DATA / "trimnn_motifs.npz") as motifs:
        counts = motifs["counts"]
        donor = motifs["patient"]
        labels = motifs["binary_DII"]
        assert counts.shape == (140, 4495) and len(np.unique(motifs["core"])) == 140
        np.testing.assert_array_equal(labels, pd.Series(y, index=patients).loc[donor])
    ranks = rankdata(counts, axis=1, method="dense")
    ranks = ranks - ranks.min(axis=1, keepdims=True)
    features = ranks / ranks.max(axis=1, keepdims=True)
    trimnn = []
    for patient in patients:
        test = donor == patient
        assert test.sum() == 4
        totals = counts[~test].sum(axis=0, dtype=np.int64)
        selected = np.lexsort((np.arange(len(totals)), -totals))[:100]
        model = LogisticRegression(C=1, solver="lbfgs", max_iter=5000, tol=1e-10, random_state=0)
        model.fit(features[~test][:, selected], labels[~test])
        trimnn.append(model.predict_proba(features[test][:, selected])[:, 1].mean())
    x = read("CN_functional_log_features.csv", index_col="patient").loc[patients]
    coef = read("cn_coefficients.csv").pivot(index="patient", columns="feature", values="coefficient")
    assert x.shape == (35, 96) and coef.shape == (35, 97)
    linear = (x * coef.loc[patients, x.columns]).sum(axis=1) + coef.loc[patients, "(Intercept)"]
    return {"TrimNN": np.array(trimnn), "Functional CN": expit(linear.to_numpy())}


def bootstrap_auroc(score, draws):
    difference = score[draws[:, 17:]][:, :, None] - score[draws[:, :17]][:, None, :]
    return ((difference > 0) + .5 * (difference == 0)).mean(axis=(1, 2))


def roc_statistics(y, score, draws):
    boot = bootstrap_auroc(score, draws)
    low, high = np.quantile(boot, [.025, .975])
    return dict(AUROC=roc_auc_score(y, score), AUROC_CI_low=low, AUROC_CI_high=high,
                AUPRC_average_precision=average_precision_score(y, score),
                correct_at_0_5=((score >= .5) == y).sum())


def empirical_mean_roc(y, predictions):
    grid = np.arange(18) / 17
    table = pd.DataFrame({"FPR": np.repeat(grid, 2)})
    for seed in SEEDS:
        fpr, tpr, _ = roc_curve(y, predictions[seed], drop_intermediate=False)
        table[f"TPR_seed{seed}"] = np.array([
            (tpr[fpr == x].min(), tpr[fpr == x].max()) for x in grid
        ]).ravel()
    table["TPR"] = table.filter(like="TPR_seed").mean(axis=1)
    np.testing.assert_allclose(table, read("b_mean_roc_points.csv")[table.columns], atol=1e-12)
    return table


def composition(features, y):
    fractions = sum(features[i] for i in COMPOSITION_SEEDS) / len(COMPOSITION_SEEDS)
    clr, dii = fractions[y == 0], fractions[y == 1]
    tests = mannwhitneyu(clr, dii, axis=0, alternative="two-sided", method="asymptotic",
                         use_continuity=True)
    table = pd.DataFrame(dict(CLR_mean=clr.mean(), DII_mean=dii.mean(), U_CLR=tests.statistic,
                              p=tests.pvalue, q=false_discovery_control(tests.pvalue, method="bh")))
    table["delta_pp"] = (table.DII_mean - table.CLR_mean) * 100
    return fractions, table.rename_axis("label").reset_index()


def neighborhood_contributions(cells, flags, labels, fractions, y):
    union = read("bc_selected_cells.csv.gz").set_index("cell_id")
    expected = cells.loc[flags.any(axis=1)].set_index("cell_id").loc[union.index]
    assert len(union) == flags.any(axis=1).sum() and union.index.is_unique
    np.testing.assert_array_equal(expected.label, union.cell_type)
    np.testing.assert_array_equal(expected.core, union.core)
    np.testing.assert_array_equal(expected.patient, union.patient)
    np.testing.assert_array_equal(flags.set_axis(cells.cell_id).loc[union.index],
                                  union[[f"selected_seed{i}" for i in SEEDS]])
    np.testing.assert_array_equal(union.eligible_annotation, union.cell_type.isin(fractions.columns))
    parts = []
    for seed in COMPOSITION_SEEDS:
        x = union[union.eligible_annotation & union[f"selected_seed{seed}"]]
        counts = x.groupby(["patient", "core", "cell_type", "CN"]).size().unstack([2, 3], fill_value=0)
        parts.append(counts.div(counts.sum(axis=1), axis=0).groupby(level=0).mean())
    joint = pd.concat(parts, axis=0).fillna(0).groupby(level=0).mean()
    np.testing.assert_allclose(joint.T.groupby(level=0).sum().T[fractions.columns], fractions)
    keys = pd.MultiIndex.from_product([labels, sorted(union.CN.unique())], names=["label", "CN"])
    joint = joint.reindex(columns=keys, fill_value=0)
    result = pd.DataFrame({"CLR_pp": joint[y == 0].mean() * 100, "DII_pp": joint[y == 1].mean() * 100})
    delta = result.DII_pp - result.CLR_pp
    result["DII_minus_CLR_pp"] = delta
    result["signed_pct_of_total_difference"] = delta / delta.groupby(level=0).transform("sum") * 100
    check(result.reset_index(), read("c_neighborhood_difference_components.csv"),
          ["label", "CN"], list(result.columns))
    return result.reset_index()


def classification():
    with np.load(DATA / "bootstrap.npz") as bootstrap:
        patients = bootstrap["patient"]
        y = bootstrap["binary_DII"]
        draws = bootstrap["bootstrap_indices"]
    assert draws.shape == (5000, 35) and not y[draws[:, :17]].any() and y[draws[:, 17:]].all()
    cohort = read("a_cohort.csv").set_index("patient").loc[patients]
    np.testing.assert_array_equal(cohort.group.eq("DII"), y)
    cells = read("sensitivity_cell_ranks.csv.gz")
    labels = sorted(read("bc_cell_type_dictionary.csv").query("included").label)
    eligible = cells.label.isin(labels)
    assert len(cells) == 253819 and cells.cell_id.is_unique and len(labels) == 25
    assert eligible.sum() == 239256 and cells.core.nunique() == 140
    reference = read("b_patient_predictions.csv")
    fixed, curves, primary_metrics = {}, {}, []
    controls = comparator_scores(patients, y)
    for name, rows in reference[reference.seed.isna()].groupby("method"):
        ordered = rows.set_index("patient").loc[patients]
        np.testing.assert_array_equal(ordered.binary_DII, y)
        score = controls[name]
        np.testing.assert_allclose(score, ordered.probability_DII, rtol=0, atol=1e-6)
        stats = roc_statistics(y, score, draws)
        fixed[name] = stats["AUROC"]
        curves[name] = roc_curve(y, score, drop_intermediate=False)[:2]
        primary_metrics.append(dict(method=name, seed=np.nan, **stats))
    assert set(fixed) == {"TrimNN", "Functional CN"}
    metrics, predictions, tests, profiles, denominators = [], [], [], [], []
    ranks = cells[[f"rank_fraction_{seed}" for seed in SEEDS]]
    for cutoff in TABLE_CUTOFFS:
        flags = ranks.ge((100 - cutoff) / 100)
        features, scores = {}, {}
        for seed in SEEDS:
            keep = flags.iloc[:, seed]
            counts = cells[keep & eligible].groupby(["patient", "core", "label"]).size()
            counts = counts.unstack(fill_value=0).reindex(columns=labels, fill_value=0)
            den = counts.sum(axis=1)
            assert len(den) == 140 and den.gt(0).all() and den.groupby(level=0).size().eq(4).all()
            before = cells[keep].groupby(["patient", "core"]).size()
            denominators.append(pd.DataFrame(dict(before_filter=before, after_filter=den,
                                                   seed=seed, top_percent=cutoff)).reset_index())
            x = counts.div(den, axis=0).groupby(level=0).mean().loc[patients]
            np.testing.assert_allclose(x.sum(axis=1), 1.)
            features[seed] = x
            profiles.append(x.assign(seed=seed, top_percent=cutoff).reset_index())
            score = scores[seed] = predict_lopo(x.to_numpy(), y)
            predictions.append(pd.DataFrame(dict(top_percent=cutoff, seed=seed, patient=patients,
                                                 binary_DII=y, probability_DII=score)))
            stats = roc_statistics(y, score, draws)
            metrics.append(dict(top_percent=cutoff, seed=seed, selected=keep.sum(), eligible=den.sum(),
                                **stats))
            if cutoff == PRIMARY:
                primary_metrics.append(dict(method="NicheEnergy", seed=seed, **stats))
        fractions, result = composition(features, y)
        tests.append(result.assign(top_percent=cutoff))
        if cutoff == PRIMARY:
            mean_roc = empirical_mean_roc(y, scores)
            curves["NicheEnergy"] = (mean_roc.FPR, mean_roc.TPR)
            main_tests = result
            main_fractions = fractions
            displayed = result.loc[result.p < .05, "label"]
            components = neighborhood_contributions(cells, flags, displayed, fractions, y)
    runs = pd.DataFrame(metrics)
    summary = runs.groupby("top_percent").AUROC.agg(["mean", "std", "min", "max"])
    for name, area in fixed.items():
        summary[f"wins_vs_{name}"] = runs.AUROC.gt(area).groupby(runs.top_percent).sum()
    np.testing.assert_allclose(auc(*curves["NicheEnergy"]), summary.loc[PRIMARY, "mean"])
    np.testing.assert_allclose(summary, read("sensitivity_summary.csv", index_col=0)[summary.columns])
    metrics = pd.DataFrame(primary_metrics)
    check(metrics, read("b_classification_metrics.csv"), ["method", "seed"],
          ["AUROC", "AUROC_CI_low", "AUROC_CI_high", "AUPRC_average_precision", "correct_at_0_5"])
    check(runs, read("sensitivity_auroc.csv"), ["top_percent", "seed"], ["selected", "eligible", "AUROC"])
    pred = pd.concat(predictions, ignore_index=True)
    keys = ["top_percent", "seed", "patient"]
    check(pred, read("sensitivity_predictions.csv"), keys, ["binary_DII", "probability_DII"], 2e-8)
    check(pred[pred.top_percent == PRIMARY], reference[reference.method == "NicheEnergy"],
          ["seed", "patient"], ["binary_DII", "probability_DII"], 2e-8)
    check(pd.concat(profiles), read("sensitivity_features.csv"), keys, labels)
    check(pd.concat(denominators), read("sensitivity_core_counts.csv"),
          keys + ["core"], ["before_filter", "after_filter"])
    comp = pd.concat(tests, ignore_index=True)
    check(comp, read("sensitivity_composition_tests.csv").rename(columns={"q_within_fraction": "q"}),
          ["top_percent", "label"], ["CLR_mean", "DII_mean", "p", "q"])
    check(main_fractions.reset_index(), read("c_patient_composition.csv"), ["patient"], labels)
    check(main_tests, read("c_group_tests.csv"), ["label"], ["U_CLR", "p", "q", "delta_pp"])
    table = summary.loc[list(TABLE_CUTOFFS), ["mean", "std", "min", "max"]].reset_index()
    table.insert(0, "method", "NicheEnergy")
    table["n_runs"] = len(SEEDS)
    for name in ("TrimNN", "Functional CN"):
        table.loc[len(table)] = [name, np.nan, fixed[name], np.nan, np.nan, np.nan, 1]
    return dict(table=table, summary=summary.reset_index(), runs=runs, predictions=pred,
                metrics=metrics, mean_roc=mean_roc, curves=curves, composition=comp,
                fractions=main_fractions, components=components, y=y)


def state_abundance(cells):
    """Reconstruct Figure 6d and the complete 34-state abundance screen."""
    inclusion = read("d_inclusion.csv").set_index("core")
    assert len(inclusion) == 140 and inclusion.n_cells.sum() == 46876
    expected = inclusion.n_cells.where(inclusion.n_cells >= 20, 0)
    np.testing.assert_array_equal(inclusion.n_ge20, expected)
    assert len(cells) == expected.sum() == 46777 and cells.core.nunique() == 129
    assert cells.cell_id.is_unique and cells.analysis_row.is_monotonic_increasing and cells.analysis_row.is_unique
    np.testing.assert_array_equal(cells.groupby("core").size().reindex(expected.index, fill_value=0), expected)
    np.testing.assert_array_equal(cells.patient, inclusion.loc[cells.core, "patient"])
    np.testing.assert_array_equal(cells.group, inclusion.loc[cells.core, "group"])
    np.testing.assert_array_equal(cells.is_S1, cells.state.eq("S1"))
    assert cells.is_S1.sum() == 7864 and cells.state.nunique() == 34

    # Average within each core, then give every eligible core equal patient weight.
    counts = pd.crosstab([cells.patient, cells.core], cells.state)
    fractions = counts.div(counts.sum(axis=1), axis=0)
    for values, filename in [(counts, "core_state_counts.csv"), (fractions, "core_state_fractions.csv")]:
        check(values.reset_index(), read(filename), ["patient", "core"], list(counts.columns))
    abundance = fractions.groupby(level="patient").mean()
    check(abundance.reset_index(), read("patient_state_fractions.csv"), ["patient"], list(counts.columns))
    abundance.index = abundance.index.astype(str)
    abundance = abundance.sort_index()
    group = read("a_cohort.csv", dtype={"patient": str}).set_index("patient").group.loc[abundance.index]
    assert group.value_counts().to_dict() == {"CLR": 17, "DII": 18}
    np.testing.assert_array_equal(cells.group, group.loc[cells.patient.astype(str)])
    reference = read("d_patient_abundance.csv", dtype={"patient": str}).set_index("patient")
    np.testing.assert_array_equal(group, reference.loc[abundance.index, "group"])
    np.testing.assert_allclose(abundance.S1, reference.loc[abundance.index, "S1_fraction"])
    donors = pd.DataFrame({"case": group.eq("DII").astype(int)})
    screen = tumor_state_tests(abundance, donors).assign(dataset="CRC", receiver="Tumour")
    states = screen.set_index("feature")
    states["n_cells"] = counts.sum()
    states["n_cores_positive"] = counts.gt(0).sum()
    states["n_patients_positive"] = abundance.gt(0).sum()
    assert len(states) == 34 and states.n_cells.is_monotonic_decreasing
    summary = []
    for name in ("CLR", "DII"):
        subset = abundance.loc[group == name]
        states[f"n_{name}"] = states[f"n_positive_{name}"] = subset.gt(0).sum()
        for feature in states.index:
            patients = subset[feature].to_numpy() * 100
            bootstrap = np.random.default_rng(20261009).choice(patients, (5000, len(patients)))
            low, high = np.quantile(bootstrap.mean(axis=1), [.025, .975])
            summary.append(dict(feature=feature, group=name, n=len(patients),
                                mean=patients.mean(), ci_low=low, ci_high=high))
    summary = pd.DataFrame(summary)
    check(states.reset_index(), read("state_abundance_screen.csv", root=CRC),
          ["dataset", "receiver", "feature"], ["mean0", "mean1", "effect", "ci_low", "ci_high", "p", "q",
          "family_size", "n_cells", "n_cores_positive", "n_patients_positive", "n_positive_CLR", "n_positive_DII"])
    cols = ["n", "mean", "ci_low", "ci_high"]
    check(summary, read("all_state_group_summary.csv"), ["feature", "group"], cols)
    s1 = summary[summary.feature == "S1"].drop(columns="feature").reset_index(drop=True)
    check(s1, read("d_abundance_summary.csv"), ["group"], cols)
    return dict(abundance=abundance.assign(group=group), states=states, screen=screen,
                abundance_summary=s1)


def matched_contrasts(cells):
    """Recompute the two paired families from means in the same 71 cores."""
    support = cells.groupby(["patient", "core", "is_S1"]).size().unstack(fill_value=0)
    reference = read("paired_core_support.csv").set_index(["patient", "core"]).sort_index()
    assert support.index.equals(reference.index)
    np.testing.assert_array_equal(support, reference[["n_nonS1", "n_S1"]])
    eligible = support.min(axis=1) >= 10
    np.testing.assert_array_equal(eligible, reference.eligible)
    matched = support.loc[eligible]
    assert len(matched) == 71 and tuple(matched.sum()) == (29370, 5012)
    assert reference[eligible].reset_index().groupby("group").patient.nunique().to_dict() == {"CLR": 16, "DII": 16}

    cores = read("e_core_means.csv")
    observed = cores.pivot(index=["donor", "sample"], columns="S1", values="n_anchors")
    pd.testing.assert_frame_equal(matched, observed, check_names=False)
    np.testing.assert_allclose(cores[CATS].sum(axis=1), 1)
    neighbor = cores.groupby(["donor", "S1"])[CATS].mean().reset_index()
    check(neighbor, read("e_patient_means.csv"), ["donor", "S1"], CATS)
    # Keep the original patient ordering for seeded tests: numeric for neighbors,
    # lexicographic for proteins.
    first = neighbor[neighbor.S1].set_index("donor")[CATS]
    other = neighbor[~neighbor.S1].set_index("donor")[CATS]
    assert len(first) == len(other) == 32 and first.index.equals(other.index)
    nstats = paired_tests(first, other, CATS)
    check(nstats, read("e_neighbor_tests.csv"), ["feature"], list(nstats.columns[1:]))
    n_delta = first - other

    proteins = read("f_core_means.csv", dtype={"donor": str})
    keys = ["donor", "sample", "S1"]
    pd.testing.assert_index_equal(proteins.astype({"donor": int}).set_index(keys).index.sort_values(),
                                  cores.set_index(keys).index.sort_values())
    names = [col for col in proteins if col not in keys]
    assert len(names) == 54 and not {"CD30", "MMP12"}.intersection(names)
    patient = proteins.groupby(["donor", "S1"])[names].mean()
    check(patient.reset_index(), read("f_patient_means.csv", dtype={"donor": str}), ["donor", "S1"], names)
    first, other = (patient.xs(flag, level="S1") for flag in (True, False))
    assert first.index.equals(other.index) and set(first.index.astype(int)) == set(n_delta.index)
    delta = first - other
    pstats = pd.DataFrame([dict(feature=col, S1_mean=first[col].mean(), nonS1_mean=other[col].mean(),
                                **paired_stats(delta[col])) for col in names])
    pstats["q"] = false_discovery_control(pstats.p, method="bh")
    pstats["family_size"] = len(pstats)
    check(pstats, read("f_protein_tests.csv"), ["feature"], list(pstats.columns[1:]))
    for values, filename in [(n_delta, "e_neighbor_fractions.csv"), (delta[PROTEINS], "f_protein_intensities.csv"),
                             (delta, "f_protein_intensities_all54.csv")]:
        ref = read(filename).pivot(index="patient", columns="feature", values="patient_difference_S1_minus_nonS1")
        assert ref.shape == values.shape
        np.testing.assert_allclose(values, ref.loc[values.index.astype(int), values.columns], atol=1e-12)
    return dict(neighbors=n_delta, neighbor_tests=nstats, proteins=delta, protein_tests=pstats)


def analyze():
    cells = read("d_tumor_cells.csv.gz")
    return dict(cores=representative_cores(), tumor_cells=cells, **classification(), **state_abundance(cells),
                **matched_contrasts(cells))
