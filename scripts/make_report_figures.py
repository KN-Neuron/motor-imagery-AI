"""Comparison figures for docs/sprawozdanie_ed.md, drawn from the tables already in the docs.

    python scripts/make_report_figures.py

Unlike make_figures.py (needs raw results/ CSVs), this reads the published tables in
docs/results.md, docs/lab_notebook.md and docs/logs/, so no number is typed in by hand.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#52514e"


def tables(text, heading):
    """First markdown table after the heading starting with ``heading``: list of rows (header first)."""
    lines = text.split("\n")
    start = next(i for i, line in enumerate(lines) if line.startswith(heading))
    rows = []
    for line in lines[start + 1:]:
        if line.startswith("|"):
            cells = [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                rows.append(cells)
        elif rows:
            break
    return rows


def value(cell):
    """'66,6 [64,2; 69,1]' or '66.6 [64.2, 69.1]' -> (66.6, 64.2, 69.1); CI is None if absent."""
    nums = [float(x) for x in re.findall(r"\d+\.\d+", re.sub(r"(\d),(\d)", r"\1.\2", cell))]
    if not nums:
        return None
    return (nums[0], nums[1], nums[2]) if len(nums) >= 3 else (nums[0], None, None)


def polish(label):
    """Translate the English fragments of the docs tables used as axis labels."""
    for en, pl in (("21 motor, 6 frontal regressed out", "21 ruchowych po regresji 6 czołowych"),
                   ("21 motor", "21 ruchowych"), ("10 frontal", "10 czołowych"), ("9 occipital", "9 potylicznych"),
                   (" (40 of 288 grid combinations)", ""), (" (8 candidates)", ""), (" (main)", " (główne)"),
                   (" none", " bez normalizacji")):
        label = label.replace(en, pl)
    return re.sub(r"(\d)\.(\d)", r"\1,\2", label)


def _axes(n_rows, title, xlim, xlabel):
    fig, ax = plt.subplots(figsize=(9, 0.42 * n_rows + 1.8))
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", color="#e5e5e2", lw=.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def _point(ax, v, y, color, label=None, marker="o"):
    m, lo, hi = v
    if lo is not None:
        ax.plot([lo, hi], [y, y], color=color, lw=2)
    ax.plot(m, y, marker, color=color, ms=8, mec="white", mew=1, label=label, ls="none")


def dots(labels, series, title, out, xlim=(48, 90), xlabel="dokładność [%]", chance=50):
    """Horizontal dot plot; ``series`` is a list of (name, color, marker, values-per-label)."""
    fig, ax = _axes(len(labels), title, xlim, xlabel)
    offs = [(i - (len(series) - 1) / 2) * 0.22 for i in range(len(series))]
    for off, (name, color, marker, vals) in zip(offs, series):
        for i, v in enumerate(vals):
            if v is not None:
                _point(ax, v, i + off, color, name if i == 0 else None, marker)
        if len(series) == 1:
            for i, v in enumerate(vals):
                right = v[2] if v[2] is not None else v[0]
                ax.annotate(f"{v[0]:.1f}".replace(".", ","), (right, i), xytext=(6, 0),
                            textcoords="offset points", va="center", fontsize=8, color=GREY)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.invert_yaxis()
    if chance is not None:
        ax.axvline(chance, color=GREY, lw=1, ls=":")
    if len(series) > 1:
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.18), ncol=len(series))
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def make(out_dir: Path) -> list[Path]:
    res = (ROOT / "docs/results.md").read_text()
    nb = (ROOT / "docs/lab_notebook.md").read_text()
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []

    def save(name, *args, **kw):
        path = out_dir / name
        dots(*args, out=path, **kw)
        made.append(path)

    rows = tables(res, "## 1.")[1:]
    save("01_zrodlo_sygnalu.png",
         [polish(f"{r[1]} | {r[2]} Hz | {r[3]} s | {r[4]}") for r in rows],
         [("", BLUE, "o", [value(r[5]) for r in rows])],
         "Skąd pochodzi wynik? Kanały, pasmo i okno (N = 106)")

    rows = tables(res, "## 2.")
    head, rows = rows[0], rows[1:]
    save("02_algorytmy.png", [polish(r[0]) for r in rows],
         [(polish(head[i]), c, mk, [value(r[i]) for r in rows])
          for i, c, mk in ((1, BLUE, "o"), (2, ORANGE, "s"), (3, AQUA, "D"))],
         "Algorytmy po usunięciu wpływu oczu (21 kanałów)", xlim=(48, 75))

    rows = [r for r in tables(res, "## 3.")[1:]]
    names = ["stare ustawienie, EEGNet", "F7/F8 < 4 Hz, EEGNet", "F7-F8, LDA",
             "główne, EEGNet", "główne, CSP+LDA EA", "główne, TS+LR EA"]
    if len(rows) != len(names):
        raise ValueError("table 3 in docs/results.md changed, update the labels")
    save("03_ruch_vs_wyobrazenie.png", names,
         [("wyobrażenie", BLUE, "o", [value(r[1]) for r in rows]),
          ("ruch wykonany", ORANGE, "s", [value(r[2]) for r in rows])],
         "Ruch wykonany a wyobrażony", xlim=(48, 90))

    rows = tables(res, "## 4.")[1:]
    save("04_strojenie.png", [polish(r[0]) for r in rows],
         [("stałe hiperparametry", BLUE, "o", [value(r[1]) for r in rows]),
          ("po strojeniu (z 95% CI)", ORANGE, "s", [value(r[2]) for r in rows])],
         "Wpływ strojenia hiperparametrów", xlim=(58, 72))

    rows = tables(nb, "### 3.3")[1:]
    parsed = [(r[0], value(r[1])) for r in rows]
    parsed = [(n, v) for n, v in parsed if v is not None]
    save("05_pierwszy_benchmark.png", [n for n, _ in parsed],
         [("", BLUE, "o", [v for _, v in parsed])],
         "Pierwszy benchmark: 64 kan., 4-40 Hz, 0,5-2,5 s (N = 105)", xlim=(48, 78))

    log = (ROOT / "docs/logs/summary_all.txt").read_text()
    found = re.findall(r"^mi_reg_mu_beta_nocue\s+(\S+).*\]\s+[\d.]+\s+([\d.]+)\s+([\d.]+)\s*$", log, re.M)
    if not found:
        raise ValueError("no mi_reg_mu_beta_nocue rows in docs/logs/summary_all.txt")
    save("07_osoby.png", [polish(m.replace("|zscore_subject_channel", " zscore").replace("|euclidean_alignment", " EA")
                                 .replace("|none", " none")) for m, _, _ in found],
         [("istotnie powyżej szansy", BLUE, "o", [(float(a), None, None) for _, a, _ in found]),
          ("dokładność ≥ 70%", ORANGE, "s", [(float(b), None, None) for _, _, b in found])],
         "Odsetek osób (wyobrażenie, ustawienie główne, N = 106)", xlim=(0, 75), xlabel="odsetek osób [%]",
         chance=None)

    rows = tables(res, "## 5.")[1:]
    # column 5 = balanced accuracy; chance differs between the 5-class and left/right tasks
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, width_ratios=[2, 1])
    groups = [(axes[0], [("7 osób", rows[0:3]), ("103 osoby", rows[3:6])],
               ["losowe\nprzykłady", "całe\npróby", "po\nosobach"], 20, "5 klas"),
              (axes[1], [("103 osoby", rows[6:8])], ["losowe\nprzykłady", "po\nosobach"], 50, "lewa/prawa")]
    for ax, sets, ticks, chance, title in groups:
        width = 0.38
        for k, (name, rr) in enumerate(sets):
            color = BLUE if name == "7 osób" else ORANGE
            xs = [i + (k - (len(sets) - 1) / 2) * (width + .03) for i in range(len(rr))]
            vals = [value(r[5])[0] for r in rr]
            bars = ax.bar(xs, vals, width, color=color, label=name)
            ax.bar_label(bars, [f"{v:.1f}".replace(".", ",") for v in vals], fontsize=8, color=GREY)
        ax.axhline(chance, color=GREY, lw=1, ls=":")
        ax.set_title(f"{title} (szansa {chance}%)", fontsize=10)
        ax.set_xticks(range(len(ticks)), ticks, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("dokładność zbalansowana [%]")
    axes[0].set_ylim(0, 90)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    path = out_dir / "06_sposob_podzialu.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    made.append(path)
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/figures"))
    for p in make(Path(ap.parse_args().out)):
        print(p)
