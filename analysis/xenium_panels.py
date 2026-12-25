"""Figure 4 and Supplementary Figures 19–21."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from module.analysis import main_xenium as x
from module.analysis.xenium_topology import plot_filtration
from module.plotting._pdf import save


def panels(data, summary):
    yield "a", x.plot_cell_types(data)
    yield "b, c", x.plot_tumor_niches(data)
    yield "d, e", x.plot_interfaces(data)
    yield "f", x.plot_interface_metrics(x.interface_metrics(2))
    yield "g", x.plot_energy(data)
    yield "h", x.plot_regional_energy(summary)
    yield "i", x.plot_topology_cells(pd.read_csv(x.SOURCE / "main_topology_cells.csv.gz"))
    yield "j", x.plot_persistence(pd.read_csv(x.SOURCE / "main_topology_intervals.csv.gz"))


def complementary(section1):
    yield "a, b", x.scale_bar(x.plot_tumor_niches(section1), 2)
    yield "c, d", x.scale_bar(x.plot_interfaces(section1), 2)
    yield "e", x.scale_bar(x.plot_energy(section1, label="Dirichlet energy"), 1)
    yield "f", x.plot_interface_metrics(x.interface_metrics(1))


def main(output):
    output.mkdir(parents=True, exist_ok=True)
    section2 = x.load_spatial()
    with np.load(x.SOURCE / "section1_spatial.npz") as source:
        section1 = dict(source)
    x.check_tumor_partition(section1)
    x.check_partitions(section1, section2).to_csv(output / "Figure4_tumor_runs.csv", index=False)
    summary = x.regional_summary()
    summary.to_csv(output / "Figure4_regional_energy.csv", index=False)
    save(output, "Figure4", panels(section2, summary))
    save(output, "FigureS19", complementary(section1))
    save(output, "FigureS20", [("", x.umaps())])
    save(output, "FigureS21", [("", plot_filtration())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
