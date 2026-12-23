"""Recompute paired S1 versus non-S1 neighborhood and protein tests (Fig. 6e,f)."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from ._io import receipt
from ._kernels.paired_neighborhood import aggregate_pairs, paired_tests, CATS
from ._kernels.protein_statistics import pair_means, paired_stats
from ._kernels.state_statistics import get_neighbors, broad_crc


def aligned_anchors(path, obs):
    """Accept crc_states output or the published cell table, preserving H5AD row order."""
    cells = pd.read_csv(path, dtype={name: str for name in
        ("donor", "patient", "sample", "core", "cell_id", "cell_id_exact")})
    cells = cells.rename(columns={"analysis_row": "row", "patient": "donor", "core": "sample"})
    ids = cells["cell_id_exact"] if "cell_id_exact" in cells else cells["cell_id"]
    tumor = obs.loc[obs.cell_type.eq("tumor cells")]
    expected = tumor.loc[tumor.groupby("sample").row.transform("size") >= 20]
    if not np.array_equal(cells.row, expected.row) or not np.array_equal(ids, expected.index.astype(str)):
        raise ValueError("Expected all tumor cells from cores with at least 20 tumor cells in H5AD row order.")
    if (not np.array_equal(cells["sample"], expected["sample"]) or
            not np.array_equal(cells.donor, expected.patients.astype(str)) or
            not np.array_equal(cells.group, np.where(expected.groups.astype(int) == 2, "DII", "CLR"))):
        raise ValueError("Anchor core, patient or inflammatory phenotype does not match H5AD.")
    if cells.state.isna().any() or not cells.state.eq("S1").any():
        raise ValueError("Each tumor cell needs a state assignment and the S1 state must be present.")
    return cells


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--h5ad", type=Path, required=True,
                        help="Full 253819-cell CRC H5AD with layers/raw_intensity and obsm/spatial")
    parser.add_argument("--anchors", type=Path, required=True,
                        help="anchors.csv.gz from crc_states or the published d_tumor_cells.csv.gz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import anndata as ad

    h = ad.read_h5ad(args.h5ad)
    obs = h.obs.copy()
    obs["sample"] = obs.patient_spot.astype(str)
    obs["row"] = np.arange(len(obs))
    cells = aligned_anchors(args.anchors, obs)
    rows = cells.row.to_numpy(int)
    # Find neighbors among all cell types within the core, excluding each focal cell.
    nn = get_neighbors(obs, np.asarray(h.obsm["spatial"], float), rows)
    neighbor = obs.cell_type.astype(str).map(broad_crc).to_numpy()[nn]
    values = np.stack([(neighbor == c).mean(1) for c in CATS], axis=1)
    counts, eligible, core, pat, first, other, delta = aggregate_pairs(cells, values, CATS)
    ecology = paired_tests(first[CATS], other[CATS], CATS)
    counts = counts.rename(columns={False: "n_nonS1", True: "n_S1"}).rename_axis("core", axis=0)
    counts["eligible"] = counts.index.isin(eligible)
    counts["patient"] = cells.groupby("sample").donor.first()
    counts["group"] = cells.groupby("sample").group.first()

    # Apply float32 arcsinh before float64 grouping.
    raw = np.asarray(h.layers["raw_intensity"], dtype=np.float32)
    names = [x.split(" - ")[0] for x in h.var_names]
    protein = pd.DataFrame(np.arcsinh(raw[rows] / 5).astype(np.float64), columns=names)
    protein = protein.drop(columns=["CD30", "MMP12"])
    if protein.shape[1] != 54 or not np.isfinite(protein.to_numpy()).all():
        raise ValueError("The protein family must contain 54 markers with finite intensities.")
    pc, pp = pair_means(protein, cells)
    ps, pn = pp.xs(True, level="S1"), pp.xs(False, level="S1")
    if set(pc.index.get_level_values("sample")) != set(eligible) or set(ps.index) != set(first.index):
        raise ValueError("The two analyses must use the same paired cores and patients.")
    pdiff = ps - pn
    tests = pd.DataFrame([dict(feature=c, S1_mean=ps[c].mean(), nonS1_mean=pn[c].mean(),
                               **paired_stats(pdiff[c])) for c in protein])
    tests["q"] = false_discovery_control(tests.p, method="bh")
    tests["family_size"] = len(tests)

    args.output.mkdir(parents=True, exist_ok=True)
    tables = {"paired_core_support": counts.reset_index(),
              "paired_neighbor_tests": ecology, "paired_neighbor_core_composition": core,
              "paired_neighbor_patient_composition": pat, "paired_neighbor_patient_differences": delta,
              "protein_primary_tests": tests, "protein_primary_core_means": pc.reset_index(),
              "protein_primary_patient_means": pp.reset_index()}
    for name, frame in tables.items():
        frame.to_csv(args.output / (name + ".csv"), index=False)
    receipt(args.output, [args.h5ad, args.anchors], eligible_cores=len(eligible), patients=len(first),
            n_S1=int(counts.loc[eligible, "n_S1"].sum()), n_nonS1=int(counts.loc[eligible, "n_nonS1"].sum()),
            neighbor_signflip_seed=20261011, neighbor_bootstrap_seed=20261012, protein_seed=20261010,
            n_permutations=10000, n_bootstrap=5000, statistical_unit="patient", core_weighting="equal",
            protein_scale="arcsinh(raw/5)", protein_BH_family=54, neighbor_BH_family=7)


if __name__ == "__main__":
    main()
