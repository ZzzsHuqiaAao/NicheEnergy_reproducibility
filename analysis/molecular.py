"""Figure 5 and Supplementary Figure 24."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from module.analysis import main_cosmx as lymph
from module.analysis import main_wholebrain as brain
from module.analysis.molecular import additional, ifit2, thbs4
from module.plotting._pdf import save


def panels(cosmx, whole):
    yield "a", lymph.plot_markers(cosmx)
    yield "b", lymph.plot_composition(cosmx)
    yield "c", lymph.plot_marker_profiles(cosmx)
    yield "d", lymph.plot_ifit2(cosmx)
    yield "e", brain.plot_markers(whole)
    yield "f, g", brain.plot_thbs4(whole)


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    cosmx, whole = lymph.load_data(), brain.load_data()
    with np.load(lymph.DATA.parent / "spatial" / "CosMx.npz") as spatial:
        row = list(spatial["methods"]).index("NicheEnergy")
        np.testing.assert_array_equal(spatial["obs_name"], cosmx["molecular"]["cell_id"])
        np.testing.assert_array_equal(np.array(lymph.NICHES)[spatial["raw"][row]], cosmx["molecular"]["niche"])
    tests, excluded = ifit2(cosmx)
    tests.to_csv(output / "Figure5_IFIT2.csv", index=False)
    pd.DataFrame([excluded]).to_csv(output / "Figure5_IFIT2_without_IFN_cells.csv", index=False)
    pd.DataFrame([thbs4(whole)]).to_csv(output / "Figure5_Thbs4.csv", index=False)
    save(output, "Figure5", panels(cosmx, whole))
    fig, rows = additional(whole)
    rows.to_csv(output / "FigureS24_detection.csv", index=False)
    save(output, "FigureS24", [("", fig)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
