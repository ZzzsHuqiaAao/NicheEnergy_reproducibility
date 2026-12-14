import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.collections import PathCollection


def save(output, name, panels):
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"pdf.fonttype": 42}), PdfPages(output / (name + ".pdf")) as pdf:
        for label, fig in panels:
            if label:
                fig.text(.005, 1.025, label, weight="bold", va="bottom", fontsize=13)
            for ax in fig.axes:
                for artist in ax.collections:
                    if isinstance(artist, PathCollection) and len(artist.get_offsets()) > 500:
                        artist.set_rasterized(True)
            pdf.savefig(fig, bbox_inches="tight", dpi=200)
            plt.close(fig)
