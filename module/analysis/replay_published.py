"""Recompute the three CRC test families from bundled patient summaries.

This replay checks the statistics for Figure 6d–f and Supplementary Figure 25.
For analysis starting from individual cells, see crc_states and crc_paired.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from ._io import receipt
from ._kernels.paired_neighborhood import CATS, paired_tests
from ._kernels.protein_statistics import paired_stats
from ._kernels.state_statistics import tumor_state_tests

ROOT = Path(__file__).resolve().parent


def compare(frame, reference, keys, columns, tolerance=1e-10):
    left = frame.set_index(keys, verify_integrity=True).sort_index()
    right = reference.set_index(keys, verify_integrity=True).sort_index()
    if not left.index.equals(right.index):
        raise AssertionError("Missing or unexpected endpoint rows.")
    errors = {}
    for column in columns:
        x = left[column].to_numpy(float)
        y = right[column].to_numpy(float)
        np.testing.assert_allclose(x, y, rtol=0, atol=tolerance, equal_nan=False,
                                   err_msg=f"Mismatch in {column}")
        errors[column] = float(np.max(np.abs(x - y)))
    return errors


def paired_rows(table, patients):
    """Align both groups to the patient order used for the seeded tests."""
    if len(table) != 2 * len(patients) or table.duplicated(["donor", "S1"]).any():
        raise ValueError("Expected one S1 and one non-S1 row per paired patient.")
    return tuple(table.loc[table.S1.eq(s)].set_index("donor").loc[patients]
                 for s in (True, False))


def replay(source, output):
    output.mkdir(parents=True, exist_ok=True)
    inputs = []
    crc = source / "crc"

    def read(name, **kwargs):
        path = crc / name
        inputs.append(path)
        return pd.read_csv(path, float_precision="round_trip", **kwargs)

    # Patient fractions average the eligible cores of each patient equally.
    fractions = read("figure6/patient_state_fractions.csv", dtype={"patient": str})
    fractions = fractions.set_index("patient", verify_integrity=True)
    group = fractions.pop("group")
    if group.value_counts().to_dict() != {"CLR": 17, "DII": 18}:
        raise ValueError("Expected 17 CLR and 18 DII patients.")
    if set(fractions) != {f"S{i}" for i in range(1, 35)}:
        raise ValueError("All 34 tumor states must enter the abundance screen.")
    np.testing.assert_allclose(fractions.sum(axis=1), 1, rtol=0, atol=1e-12)
    donors = group.map({"CLR": 0, "DII": 1}).to_frame("case")
    state = tumor_state_tests(fractions, donors)
    state["receiver"] = "Tumour"
    state["dataset"] = "CRC"
    checks = {
        "state_34": compare(state, read("state_abundance_screen.csv"),
                            ["dataset", "receiver", "feature", "endpoint"],
                            ["n", "n0", "n1", "mean0", "mean1", "effect", "p", "q",
                             "ci_low", "ci_high", "family_size"])
    }
    state.to_csv(output / "state_abundance_screen_recomputed.csv", index=False)

    # The neighborhood and protein tests use the same 32 patients, but the
    # original random signs were assigned in numeric and string order, respectively.
    pair = read("figure6/e_patient_means.csv", dtype={"donor": str})
    patients = sorted(pair.donor.unique(), key=int)
    if len(patients) != 32 or group.loc[patients].value_counts().to_dict() != {"CLR": 16, "DII": 16}:
        raise ValueError("Expected 16 paired patients per group.")
    first, other = paired_rows(pair, patients)
    neighbors = paired_tests(first[CATS], other[CATS], CATS)
    checks["neighbor_7"] = compare(
        neighbors, read("figure6/e_neighbor_tests.csv"), ["feature"],
        ["n", "effect", "p", "q_family", "ci_low", "ci_high", "S1_mean", "other_mean"])
    neighbors.to_csv(output / "paired_neighbor_tests_recomputed.csv", index=False)

    proteins = read("figure6/f_patient_means.csv", dtype={"donor": str})
    names = [c for c in proteins if c not in {"donor", "S1"}]
    if len(names) != 54:
        raise ValueError("All 54 eligible proteins must enter BH correction.")
    first, other = paired_rows(proteins, sorted(patients))
    tests = pd.DataFrame([
        dict(feature=c, S1_mean=first[c].mean(), nonS1_mean=other[c].mean(),
             **paired_stats(first[c] - other[c])) for c in names
    ])
    tests["q"] = false_discovery_control(tests.p, method="bh")
    checks["protein_54"] = compare(
        tests, read("figure6/f_protein_tests.csv"), ["feature"],
        ["n", "effect", "p", "q", "ci_low", "ci_high", "S1_mean", "nonS1_mean"])
    tests.to_csv(output / "protein_primary_tests_recomputed.csv", index=False)
    receipt(output, inputs, status="PASS", checks=checks,
            tested_families={"state": len(state), "neighbors": len(neighbors), "proteins": len(tests)},
            scope="CRC statistical tests from patient summaries.")
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "source_data")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
