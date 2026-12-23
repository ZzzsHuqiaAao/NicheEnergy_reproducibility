"""Figure 3 and Supplementary Figures 6–20."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from module.analysis.main_mtg import load_data, plot_umap
from module.analysis.spatial import (
    CORES, EXAMPLES, load, main_energy, main_partition, partition, umap_page,
)
from module.plotting._pdf import save


def render(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    panels = [plot_umap(load_data()), main_energy(), *(main_partition(ds) for ds in EXAMPLES)]
    save(output, 'Figure3', zip('abcde', panels))
    for page in range(3):
        fig = umap_page(page)
        fig.savefig(output / f'FigureS{6 + page}.pdf', dpi=180)
        plt.close(fig)
    panels = [(ds, sec) for ds in ('MTG', 'STG') for sec in np.unique(load(ds)['section'])
              if sec != EXAMPLES['MTG']]
    panels.extend(('WB_' + n, 'C57BL6J-' + n) for n in ('2.026', '2.037', '2.040'))
    panels.extend(('CRC', core) for core in CORES)
    panels.append(('CosMx', EXAMPLES['CosMx']))
    for number, (dataset, section) in enumerate(panels, start=9):
        fig = partition(dataset, section)
        fig.savefig(output / f'FigureS{number}.pdf', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    render(parser.parse_args().output)
