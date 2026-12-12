import matplotlib.pyplot as plt
from preprocessing import FIGURES_DIR


def save_figure(filename):

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plt.savefig(
        FIGURES_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )