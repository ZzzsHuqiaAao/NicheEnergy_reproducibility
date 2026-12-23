"""Figure 6, Supplementary Figure S25 and Supplementary Table S1."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from module.analysis.main_crc import analyze, figure6, figure_s25


def run(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    data = analyze()
    for name, draw in [("Figure6", figure6), ("FigureS25", figure_s25)]:
        fig = draw(data)
        with plt.rc_context({"pdf.fonttype": 42}):
            fig.savefig(output / f"{name}.pdf", dpi=600)
        plt.close(fig)
    data["table"].to_csv(output / "TableS1.csv", index=False)
    detail = output / "crc"
    detail.mkdir(exist_ok=True)
    for name in ("summary", "runs", "predictions", "metrics", "mean_roc", "composition",
                 "components", "screen", "abundance_summary",
                 "neighbor_tests", "protein_tests"):
        data[name].to_csv(detail / f"{name}.csv", index=False)
    data["states"].to_csv(detail / "FigureS25.csv")
    print(data["summary"].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
