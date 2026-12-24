"""Prepare the three MERFISH sections from the public animal 2 H5AD."""
import argparse
from pathlib import Path

import anndata as ad
import numpy as np

from model.benchmarking.data.inputs import check_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    path = check_source(args.input_dir / "MERFISH_animal2.h5ad")
    source = ad.read_h5ad(path)
    sections = ["C57BL6J-2.026", "C57BL6J-2.037", "C57BL6J-2.040"]
    data = source[source.obs["brain_section_label"].isin(sections)].copy()
    data.obs_names_make_unique()
    data.obs["batch"] = data.obs["brain_section_label"].astype("category")
    data.obs["cell_type"] = data.obs["cell_type"].astype("category")
    data.obs["niche"] = data.obs["major_brain_region"].astype("category")
    data.obsm["spatial"] = data.obsm["X_spatial_coords"][:, :2].astype(np.float32)
    data.layers["counts"] = data.raw.X.copy()
    data.obs["section_for_plot"] = data.obs["brain_section_label"].astype(str)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    data.write_h5ad(args.output_dir / "MERFISH_animal2_subset_fig25_35_37.h5ad")


if __name__ == "__main__":
    main()
