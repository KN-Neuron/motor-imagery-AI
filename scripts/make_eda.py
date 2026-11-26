"""Exploratory analysis of the imagery runs for docs/sprawozdanie_ed.md.

    python scripts/make_eda.py --data-dir ~/documents/datasets/eegmmidb

Writes docs/figures/eda_*.png and docs/logs/eda.md. Descriptive only: uses all subjects and
labels, so nothing here may be used to choose a model configuration.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mne  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import welch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.make_report_figures import BLUE, GREY, ORANGE  # noqa: E402
from src.eval.data import build_epochs, load_raw  # noqa: E402
from src.eval.stats import bootstrap_ci  # noqa: E402

CLASSES = (("lewa", BLUE), ("prawa", ORANGE))


def _band_plot(ax, x, per_subject, color, label):
    """Mean over subjects (subjects x len(x)) with a band of +-1 standard error."""
    m = per_subject.mean(0)
    se = per_subject.std(0, ddof=1) / np.sqrt(len(per_subject))
    ax.plot(x, m, color=color, lw=2, label=label)
    ax.fill_between(x, m - se, m + se, color=color, alpha=.2, lw=0)


def per_subject_mean(X, y, s, cls):
    """(subjects, ...) average of the trials of class ``cls``."""
    return np.stack([X[(s == i) & (y == cls)].mean(0) for i in np.unique(s)])


def _save(fig, path):
    ax = fig.axes[0]
    ax.legend(frameon=False, fontsize=8)
    for a in fig.axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def run(data_dir: str, fig_dir: Path, md_path: Path):
    mne.set_log_level("WARNING")
    raw = load_raw({"data_dir": data_dir, "runs": ["R04", "R08", "R12"], "exclude": "none"})
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. trial counts and class balance
    X, y, s, ch, _ = build_epochs(raw, (0.5, 45.0), 0.0, 4.0, channels=["C3..", "C4..", "F7..", "F8.."])
    ids = np.unique(s)
    counts = np.array([[((s == i) & (y == c)).sum() for c in (0, 1)] for i in ids])
    total = counts.sum(1)
    fig, ax = plt.subplots(figsize=(9, 3.2))
    for c, (name, color) in enumerate(CLASSES):
        ax.hist(counts[:, c], bins=np.arange(counts.min() - .5, counts.max() + 1.5), color=color,
                alpha=.65, label=name)
    ax.set_xlabel("liczba prób danej klasy u jednej osoby")
    ax.set_ylabel("liczba osób")
    _save(fig, fig_dir / "eda_1_liczba_prob.png")

    # 2. power spectrum on C3 and C4, per class (0.5-4 s)
    sf = 160
    freqs, psd = welch(X[:, :2, 80:], fs=sf, nperseg=320, axis=-1)
    keep = (freqs >= 2) & (freqs <= 40)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for k, (ax, name) in enumerate(zip(axes, ("C3", "C4"))):
        for c, (label, color) in enumerate(CLASSES):
            db = 10 * np.log10(per_subject_mean(psd[:, k, keep], y, s, c) * 1e12)
            _band_plot(ax, freqs[keep], db, color, label)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("częstotliwość [Hz]")
    axes[0].set_ylabel("moc [dB, µV²/Hz]")
    _save(fig, fig_dir / "eda_2_psd_c3_c4.png")

    # 3. F7 minus F8 time course below 4 Hz, per class
    Xl, yl, sl, _, _ = build_epochs(raw, (0.5, 4.0), 0.0, 4.0, channels=["F7..", "F8.."])
    diff = (Xl[:, 0] - Xl[:, 1]) * 1e6
    t = np.arange(diff.shape[1]) / sf
    fig, ax = plt.subplots(figsize=(9, 3.4))
    curves = []
    for c, (label, color) in enumerate(CLASSES):
        curves.append(per_subject_mean(diff, yl, sl, c))
        _band_plot(ax, t, curves[-1], color, label)
    ax.axhline(0, color=GREY, lw=.8, ls=":")
    ax.set_xlabel("czas od bodźca [s]")
    ax.set_ylabel("F7 minus F8 [µV]")
    _save(fig, fig_dir / "eda_3_f7_f8.png")

    # numbers quoted in the report
    d = (curves[1] - curves[0])[:, (t >= .5) & (t <= 4)].mean(1)
    lo, hi = bootstrap_ci(d)
    lines = [
        "# EDA (przebiegi wyobrażenia ruchu R04, R08, R12; pasmo 0,5-45 Hz, okno 0-4 s)", "",
        f"- osoby: {len(ids)}",
        f"- próby: {len(y)} (lewa {int((y == 0).sum())}, prawa {int((y == 1).sum())})",
        f"- próby na osobę: min {total.min()}, mediana {np.median(total):.0f}, max {total.max()}",
        f"- osoby z liczbą prób inną niż 45: {int((total != 45).sum())}",
        f"- udział klasy większościowej: {max((y == 0).mean(), (y == 1).mean()):.1%}",
        f"- F7 minus F8 (0,5-4 Hz), średnia z 0,5-4 s, prawa minus lewa: {d.mean():.1f} µV "
        f"[{lo:.1f}; {hi:.1f}] (95% CI po osobach)",
        f"- osoby ze znakiem zgodnym ze średnią: {(np.sign(d) == np.sign(d.mean())).mean():.1%}",
    ]
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    a = ap.parse_args()
    run(str(Path(a.data_dir).expanduser()), ROOT / "docs/figures", ROOT / "docs/logs/eda.md")
