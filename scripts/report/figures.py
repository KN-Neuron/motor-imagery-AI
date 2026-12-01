# ruff: noqa: E501  (report prose and figure captions in long Polish strings)
"""Figures and tables of the status report, run with the project venv (scripts/report/make_report.sh).

Reads results/ (earlier runs, results/preview), the epoch cache (cache/unified) and the code; writes PNGs and
CSVs into $REPORT_DIR/fig and $REPORT_DIR/tab (default results/report). No training happens here.
"""

import glob
import json
import os
import pickle
import shlex
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("REPORT_DIR", REPO / "results/report")).resolve()
FIG, TAB = W / "fig", W / "tab"
FIG.mkdir(parents=True, exist_ok=True), TAB.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(REPO))
from src.eval.nlnso import nlnso_splits  # noqa: E402
from src.eval.stats import binomial_threshold, bootstrap_ci, n_subjects_paired, wolpaw_itr  # noqa: E402
from src.eval.typing_cost import BRAINBOARD_STATIC, char_weights, expected_actions, ring_moves  # noqa: E402
from src.eval.unified import stratified_subject_splits  # noqa: E402

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.bbox": "tight",
    }
)
CACHE_USED = {}
C = {"physionet": "#4477aa", "bci_iv_2a": "#ee6677", "bci_iv_2b": "#228833"}
NAMES = {"physionet": "PhysioNet", "bci_iv_2a": "BCI IV 2a", "bci_iv_2b": "BCI IV 2b"}


def save(fig, name):
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


# ---------------------------------------------------------------- legacy PhysioNet results
def legacy():
    rows = [
        ("stary setting: 64 kan., 0,5-45 Hz, 0-4 s", 83.5, 81.5, 85.5, "oko"),
        ("tylko F7 i F8, poniżej 4 Hz", 81.3, 79.1, 83.4, "oko"),
        ("tylko kanały czołowe, 0,5-45 Hz", 81.5, 79.3, 83.7, "oko"),
        ("F7-F8, LDA", 77.4, 75.1, 79.7, "oko"),
        ("kanały ruchowe, 0,5-45 Hz", 81.0, 78.6, 83.2, "oko"),
        ("kanały potyliczne, 0,5-45 Hz", 69.1, 67.1, 71.0, "kontrola"),
        ("64 kan., 7-30 Hz, bez pierwszych 0,5 s", 65.1, 62.6, 67.7, "MI"),
        ("MI po regresji oka: 21 kan., 7-30 Hz, 0,5-4 s", 66.6, 64.2, 69.1, "MI"),
        ("replikacja CNN-GRU, L/P, podział po osobach", 51.2, 50.4, 52.1, "replikacja"),
    ]
    df = pd.DataFrame(rows, columns=["eksperyment", "acc", "lo", "hi", "grupa"])
    col = {"oko": "#cc6677", "kontrola": "#999933", "MI": "#4477aa", "replikacja": "#888888"}
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(df))[::-1]
    ax.barh(y, df.acc, color=[col[g] for g in df.grupa], height=0.6)
    ax.errorbar(df.acc, y, xerr=[df.acc - df.lo, df.hi - df.acc], fmt="none", ecolor="k", lw=0.8)
    ax.set_yticks(y, df["eksperyment"])
    ax.axvline(50, color="0.4", ls=":", lw=1)
    ax.set_xlim(45, 90)
    ax.set_xlabel("dokładność na nowych osobach (%), 95% CI bootstrap po osobach, N = 106")
    for g, c in col.items():
        ax.barh([], [], color=c, label=g)
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "legacy_eye")
    df.to_csv(TAB / "legacy_eye.csv", index=False)

    m = pd.DataFrame(
        [("EEGNet zscore", 66.6, 64.7), ("CSP+LDA EA", 66.2, 69.4), ("TS+LR EA", 64.5, 69.8)],
        columns=["model", "MI", "MM"],
    )
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(len(m))
    ax.bar(x - 0.18, m.MI, 0.36, label="wyobrażenie (MI)", color="#4477aa")
    ax.bar(x + 0.18, m.MM, 0.36, label="wykonanie (MM)", color="#ddaa33")
    ax.set_xticks(x, m.model)
    ax.set_ylim(50, 75)
    ax.axhline(50, color="0.4", ls=":")
    ax.set_ylabel("dokładność (%)")
    ax.legend(fontsize=7)
    save(fig, "legacy_mi_mm")

    # window: with or without the first 0.5 s after the cue (docs/lab_notebook.md 3.4, 3.5, 3.7)
    win = pd.DataFrame(
        [
            ("64 kan., 7-30 Hz", 81.8, 65.0),
            ("64 kan., 0,5-45 Hz", 83.5, 78.5),
            ("21 kan. ruchowych po regresji oka, 7-30 Hz", 68.8, 66.7),
            ("64 kan., 7-30 Hz, bez normalizacji", 68.6, 61.1),
        ],
        columns=["ustawienie", "w0", "w05"],
    )
    win.to_csv(TAB / "window.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.0, 2.6))
    y = np.arange(len(win))[::-1]
    ax.barh(y + 0.18, win.w0, 0.36, color="#cc6677", label="okno 0-4 s (z bodźcem i sakkadą)")
    ax.barh(y - 0.18, win.w05, 0.36, color="#4477aa", label="okno 0,5-4 s")
    for yy, a0, a5 in zip(y, win.w0, win.w05):
        ax.text(
            max(a0, a5) + 0.5, yy, f"-{a0 - a5:.1f} pp".replace(".", ","), va="center", fontsize=7
        )
    ax.set_yticks(y, win["ustawienie"])
    ax.set_xlim(50, 92)
    ax.axvline(50, color="0.4", ls=":")
    ax.set_xlabel("dokładność na nowych osobach (%), EEGNet, PhysioNet N = 106")
    ax.legend(fontsize=7, loc="lower right")
    save(fig, "legacy_window")

    mi_f = REPO / "results/local/mi_eegnet/per_subject.csv"
    if not mi_f.exists():
        return {}
    mi = pd.read_csv(mi_f)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.hist(100 * mi.acc, bins=20, color="#4477aa")
    thr = 100 * binomial_threshold(int(mi.n_trials.median()))
    ax.axvline(
        thr,
        color="tab:red",
        ls="--",
        lw=1,
        label=f"próg p<0,05 ({thr:.0f}%, {int(mi.n_trials.median())} prób)",
    )
    ax.axvline(50, color="0.4", ls=":", lw=1, label="poziom losowy")
    ax.set_xlabel("dokładność per osoba (%)")
    ax.set_ylabel("liczba osób")
    ax.legend(fontsize=7)
    save(fig, "legacy_mi_hist")
    return {
        "mi_eegnet_n": len(mi),
        "mi_eegnet_mean": float(mi.acc.mean()),
        "mi_eegnet_frac_sig": float(np.mean(100 * mi.acc >= thr)),
    }


# ---------------------------------------------------------------- data from the epoch caches
def caches():
    out, lat, eog = [], [], {}
    # newest cache per (dataset, EOG method) with the default 7-30 Hz bipolar3 setting: older files may
    # come from older code (the cache key did not include the code version before 2026-12-01)
    files = sorted(
        glob.glob(str(REPO / "cache/unified/*.pkl")), key=lambda f: -Path(f).stat().st_mtime
    )
    for f in files:
        d = pickle.load(open(f, "rb"))
        i = d.info
        ds = i["dataset"]
        if (
            i.get("montage") != "bipolar3"
            or tuple(i["filter"]["band"]) != (7.0, 30.0)
            or i.get("normalization") != "zscore_subject_channel"
            or i.get("norm_fit", "all") != "all"
            or i.get("class_names", ["left_hand", "right_hand"]) != ["left_hand", "right_hand"]
        ):
            continue
        key = (ds, i["eog"]["method"])
        if key in eog:
            continue
        eog[key] = d
        CACHE_USED[key] = (
            Path(f).name,
            i.get("data_source"),
            "nowy klucz" if "norm_fit" in i else "stary klucz",
        )
    for ds in ("physionet", "bci_iv_2a", "bci_iv_2b"):
        d = eog.get((ds, "highpass"))
        if d is None:
            continue
        per = d.meta.groupby("subject_uid").size()
        out.append(
            dict(
                zbior=NAMES[ds],
                osoby=per.size,
                proby=len(d.y),
                proby_na_osobe_mediana=int(per.median()),
                min=int(per.min()),
                max=int(per.max()),
                sesje=", ".join(sorted(d.meta.session.astype(str).unique())),
                lewa=int((d.y == 0).sum()),
                prawa=int((d.y == 1).sum()),
                ksztalt=f"{d.X.shape[1]} x {d.X.shape[2]}",
            )
        )
        lv = np.log(d.X.astype(np.float64).var(axis=2))  # trials x channels (C3, Cz, C4 bipolar)
        df = pd.DataFrame({"uid": d.meta.subject_uid.values, "y": d.y, "lat": lv[:, 2] - lv[:, 0]})
        g = df.groupby(["uid", "y"]).lat.mean().unstack()
        g.columns = ["left", "right"]
        g["dataset"] = ds
        lat.append(g.reset_index())
    pd.DataFrame(out).to_csv(TAB / "datasets.csv", index=False)
    if not out:
        return pd.DataFrame(out)

    # trials per subject
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4))
    for ax, ds in zip(axes, ("physionet", "bci_iv_2a", "bci_iv_2b")):
        d = eog[(ds, "highpass")]
        per = d.meta.groupby(["subject_uid", "session"]).size().unstack(fill_value=0)
        per.plot.bar(
            stacked=True,
            ax=ax,
            legend=ds != "physionet",
            width=0.85,
            color=plt.cm.tab10.colors[: per.shape[1]],
        )
        ax.set_title(NAMES[ds])
        ax.set_xticks([])
        ax.set_xlabel(f"{per.shape[0]} osób")
        if ds != "physionet":
            ax.legend(title="sesja", fontsize=6, title_fontsize=6, ncol=2)
    axes[0].set_ylabel("próby L/P na osobę")
    save(fig, "data_trials")

    # lateralisation: log var(C4) - log var(C3), left vs right cue
    lat = pd.concat(lat)
    fig, axes = plt.subplots(1, 3, figsize=(8.2, 2.9), gridspec_kw={"wspace": 0.35})
    rows = []
    for ax, ds in zip(axes, ("physionet", "bci_iv_2a", "bci_iv_2b")):
        g = lat[lat.dataset == ds]
        diff = g["left"] - g["right"]
        ax.scatter(g["right"], g["left"], s=8, color=C[ds], alpha=0.7)
        lim = [min(g[["left", "right"]].min()), max(g[["left", "right"]].max())]
        ax.plot(lim, lim, color="0.5", lw=0.8)
        ax.set_title(
            f"{NAMES[ds]}: {int((diff < 0).sum())}/{len(diff)} osób\nzgodnie ze znakiem", fontsize=8
        )
        ax.set_xlabel("wskazówka: prawa ręka")
        from scipy.stats import wilcoxon

        p = wilcoxon(diff).pvalue
        rows.append(
            dict(
                zbior=NAMES[ds],
                osoby=len(diff),
                srednia_roznica=diff.mean(),
                ujemnych=int((diff < 0).sum()),
                p_wilcoxon=p,
            )
        )
    axes[0].set_ylabel("wskazówka: lewa ręka")
    fig.suptitle(
        "log var(C4) - log var(C3), 7-30 Hz, 0,5-4 s, średnia per osoba (punkt pod przekątną = ERD po stronie przeciwnej)",
        fontsize=8,
        y=1.08,
    )
    save(fig, "data_lateralisation")
    pd.DataFrame(rows).to_csv(TAB / "lateralisation.csv", index=False)

    # how much each EOG method changes X (relative to none), 7-30 Hz
    rows = []
    for ds in ("bci_iv_2a", "bci_iv_2b"):
        base = eog.get((ds, "none"))
        for m in ("highpass", "regression_eog"):
            d = eog.get((ds, m))
            if base is None or d is None or d.X.shape != base.X.shape:
                continue
            for uid in base.meta.subject_uid.unique():
                k = (base.meta.subject_uid == uid).to_numpy()
                rel = np.linalg.norm(d.X[k] - base.X[k]) / np.linalg.norm(base.X[k])
                rows.append(dict(dataset=ds, method=m, uid=uid, rel=100 * rel))
    e = pd.DataFrame(rows)
    e.to_csv(TAB / "eog_effect.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    for j, (key, g) in enumerate(e.groupby(["dataset", "method"])):
        ax.scatter(
            np.full(len(g), j) + np.random.RandomState(j).uniform(-0.15, 0.15, len(g)),
            g.rel,
            s=10,
            color=C[key[0]],
        )
    labels = [f"{NAMES[a]}\n{b}" for a, b in e.groupby(["dataset", "method"]).groups]
    ax.set_xticks(range(len(labels)), labels, fontsize=7)
    ax.set_yscale("log")
    ax.set_ylabel("|X - X_none| / |X_none| (%), skala log.")
    ax.set_title("Ile metoda EOG zmienia sygnał w paśmie 7-30 Hz (per osoba)", fontsize=8)
    save(fig, "eog_effect")
    return pd.DataFrame(out)


# ---------------------------------------------------------------- protocols
def protocols():
    fig, axes = plt.subplots(
        1, 3, figsize=(8.6, 3.0), gridspec_kw={"width_ratios": [1, 1, 1.3], "wspace": 0.45}
    )
    subj = np.arange(9)
    for ax, (title, n_outer, mv) in zip(
        axes[:2], (("N-LNSO, 5 foldów, 9 osób", 5, 1), ("LOSO, 9 osób, 2 os. walid.", 0, 2))
    ):
        M = np.zeros((9, 9))
        for k, tr, va, te in nlnso_splits(subj, n_outer, 0.15, 0, mv):
            M[k, tr], M[k, va], M[k, te] = 1, 2, 3
        n = int((M.sum(1) > 0).sum())
        ax.imshow(
            M[:n],
            cmap=matplotlib.colors.ListedColormap(["white", "#bbccee", "#ddaa33", "#cc3311"]),
            vmin=0,
            vmax=3,
            aspect="auto",
        )
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("osoba")
        ax.set_ylabel("fold")
        ax.set_xticks(range(9)), ax.set_yticks(range(n))
    uids = (
        [f"physionet:{i}" for i in range(105)]
        + [f"bci_iv_2a:{i}" for i in range(9)]
        + [f"bci_iv_2b:{i}" for i in range(9)]
    )
    groups = [u.split(":")[0] for u in uids]
    comp = []
    for k, tr, va, te in stratified_subject_splits(uids, groups, 5, 0.15, 0, 5):
        comp.append({g: sum(u.startswith(g) for u in te) for g in C})
    plain = []
    for k, tr, va, te in nlnso_splits(np.array(uids), 5, 0.15, 0):
        plain.append({g: sum(str(u).startswith(g) for u in te) for g in C})
    ax = axes[2]
    w = 0.38
    for j, (lab, cc) in enumerate((("losowe", plain), ("stratyfikowane", comp))):
        bottom = np.zeros(5)
        for g in ("bci_iv_2a", "bci_iv_2b"):
            v = np.array([c[g] for c in cc])
            ax.bar(
                np.arange(5) + (j - 0.5) * w,
                v,
                w,
                bottom=bottom,
                color=C[g],
                edgecolor="k" if j else "none",
                lw=0.5,
                label=NAMES[g] if j == 0 else None,
            )
            bottom += v
    ax.set_xticks(range(5), [f"fold {i}" for i in range(5)], fontsize=7)
    ax.set_ylabel("osoby 2a / 2b w teście")
    ax.set_title("pooled 123 osoby: losowo (lewy)\nvs stratyfikacja (prawy)", fontsize=8)
    ax.legend(fontsize=7)
    fig.text(
        0.02,
        -0.04,
        "kolory macierzy: niebieski trening, żółty walidacja (wybór checkpointu), czerwony test (raz)",
        fontsize=7,
    )
    save(fig, "protocols")


# ---------------------------------------------------------------- statistics methods
def stats_methods(eegnet_cmp: Path):
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 2.6), gridspec_kw={"wspace": 0.45})
    n = np.arange(20, 401, 5)
    for k, c in ((2, "#4477aa"), (3, "#228833"), (4, "#ee6677")):
        axes[0].plot(
            n, [100 * binomial_threshold(int(x), 0.05, 1 / k) for x in n], color=c, label=f"K = {k}"
        )
        axes[0].axhline(100 / k, color=c, ls=":", lw=0.8)
    axes[0].set_xlabel("liczba prób testowych osoby")
    axes[0].set_ylabel("próg istotności (%)")
    axes[0].set_title("binomial per osoba, p < 0,05", fontsize=8)
    axes[0].legend(fontsize=7)
    acc = np.linspace(0.25, 1, 200)
    for k, c in ((2, "#4477aa"), (3, "#228833"), (4, "#ee6677")):
        axes[1].plot(100 * acc, wolpaw_itr(acc, k), color=c, label=f"K = {k}")
    axes[1].axvline(66.6, color="0.5", ls=":")
    axes[1].set_xlabel("dokładność (%)")
    axes[1].set_ylabel("bit / decyzję")
    axes[1].set_title("ITR (Wolpaw 2002)", fontsize=8)
    axes[1].legend(fontsize=7)
    # power from the observed SD of per-subject differences (EEGNet regression vs none)
    cond = (
        pd.read_csv(eegnet_cmp / "conditions.csv")
        if (eegnet_cmp / "conditions.csv").exists()
        else pd.DataFrame(columns=["dataset", "subject_uid", "condition", "acc"])
    )
    sds = {}
    for ds, g in cond.groupby("dataset"):
        w = g.pivot_table(index="subject_uid", columns="condition", values="acc")
        sds[ds] = float((w.iloc[:, 0] - w.iloc[:, 1]).std())
    deltas = np.arange(0.01, 0.101, 0.005)
    for ds, sd in sds.items():
        axes[2].plot(
            100 * deltas,
            [n_subjects_paired(sd, d) for d in deltas],
            color=C[ds],
            label=f"{NAMES[ds]} (SD różnic {100 * sd:.1f} pp)",
        )
    axes[2].axhline(9, color="k", ls="--", lw=0.8, label="9 osób")
    axes[2].set_ylim(0, 60)
    axes[2].set_xlabel("różnica do wykrycia (pp)")
    axes[2].set_ylabel("potrzebna liczba osób")
    axes[2].set_title("moc 0,8, alfa 0,05, t sparowany", fontsize=8)
    axes[2].legend(fontsize=6)
    save(fig, "stats_methods")
    return sds


def typing_fig():
    w = char_weights(None, BRAINBOARD_STATIC)
    acc = np.linspace(0.5, 1, 101)
    act = [expected_actions(BRAINBOARD_STATIC, max(p, 1e-6), w) for p in acc]
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 2.8), gridspec_kw={"wspace": 0.55})
    axes[0].plot(100 * acc, 60 / (np.array(act) * 4), color="k", label="znaki / min")
    ax2 = axes[0].twinx()
    ax2.plot(100 * acc, wolpaw_itr(acc, 2) * 15, color="#ee6677", label="bit / min (ITR)")
    ax2.set_ylabel("bit / min", color="#ee6677")
    for x, lab in ((66.6, "66,6%"), (83.5, "83,5%")):
        axes[0].axvline(x, color="0.6", ls=":")
        axes[0].text(x, 1.5, lab, fontsize=7, rotation=90)
    axes[0].set_xlabel("dokładność dekodera L/P (%)")
    axes[0].set_ylabel("znaki / min (4 s na akcję)")
    axes[0].set_title("Speller BrainBoard 5x6: znaki/min vs ITR", fontsize=8)
    ps = (1.0, 0.835, 0.7, 0.666)
    for p in ps:
        axes[1].plot(
            range(6), [ring_moves(6, 0, t, p) for t in range(6)], marker="o", ms=3, label=f"p = {p}"
        )
    axes[1].set_xlabel("pozycja celu na pierścieniu 6 (start 0)")
    axes[1].set_ylabel("oczekiwana liczba ruchów")
    axes[1].set_title("czas trafienia łańcucha Markowa", fontsize=8)
    axes[1].legend(fontsize=7)
    save(fig, "typing_model")
    rows = [
        dict(
            acc=p,
            itr=float(wolpaw_itr(p, 2)),
            actions=expected_actions(BRAINBOARD_STATIC, p, w),
            cpm=60 / (expected_actions(BRAINBOARD_STATIC, p, w) * 4),
        )
        for p in (1.0, 0.9, 0.835, 0.7, 0.666, 0.55)
    ]
    pd.DataFrame(rows).to_csv(TAB / "typing_table.csv", index=False)


# ---------------------------------------------------------------- server matrix and runtime estimate
TRIALS = {
    ("physionet", 2): 4723,
    ("bci_iv_2a", 2): 2592,
    ("bci_iv_2b", 2): 6520,
    ("physionet", 4): 9446,
    ("bci_iv_2a", 4): 5184,
    ("physionet", 3): 7085,
    ("bci_iv_2a", 3): 3888,
}
SUBJ = {"physionet": 105, "bci_iv_2a": 9, "bci_iv_2b": 9}
DL = {"eegnet", "shallow", "eegnet_maxnorm", "deep", "eegnet_transformer"}


def opt(c, name):
    if name not in c:
        return []
    i, out = c.index(name), []
    for t in c[i + 1 :]:
        if t.startswith("--"):
            break
        out.append(t)
    return out


def matrix(rate: float):
    r = subprocess.run(
        ["bash", "scripts/run_paper_night.sh"],
        cwd=REPO,
        capture_output=True,
        text=True,
        env={"DRY_RUN": "1", "PATH": os.environ.get("PATH", "/usr/bin:/bin")},
    )
    cmds = [shlex.split(x) for x in r.stdout.splitlines() if x.startswith("python ")]
    rows = []
    for c in cmds:
        script = c[1].split("/")[-1]
        if script != "run_unified.py":
            rows.append(
                dict(
                    skrypt=script,
                    run=Path((opt(c, "--out") or ["-"])[0]).name,
                    tryb="-",
                    config="-",
                    zbiory="-",
                    pipelines=" ".join(opt(c, "--pipelines")),
                    trial_epochs=0,
                )
            )
            continue
        cfg = Path(opt(c, "--config")[0]).stem
        mode = opt(c, "--mode")[0]
        dss = opt(c, "--datasets")
        pipes = opt(c, "--pipelines")
        k = 4 if "4class" in cfg else 3 if "3class" in cfg else 2
        seeds, epochs = len(opt(c, "--seeds")), int(opt(c, "--epochs")[0])
        n_dl = sum(p in DL for p in pipes)
        te = 0.0
        for ds in dss:
            kk = k if (ds, k) in TRIALS else 2
            n = TRIALS[(ds, kk)]
            if mode == "within":
                n_outer = int((opt(c, "--n-outer") or ["5"])[0]) or SUBJ[ds]
                te += n_outer * n * 0.7  # ~70 % of the trials train in each fold
            elif mode == "session":
                te += n * (0.5 if ds == "bci_iv_2a" else 0.6) * 0.8
            elif mode in ("cross", "pooled"):
                pass
        if mode == "cross":
            te = TRIALS[("physionet", k if ("physionet", k) in TRIALS else 2)] * 0.85
        if mode == "pooled":
            te = 5 * sum(TRIALS[(d, 2)] for d in dss) * 0.7
        trial_epochs = te * epochs * seeds * n_dl
        rows.append(
            dict(
                skrypt=script,
                run=Path(opt(c, "--out")[0]).name,
                tryb=mode,
                config=cfg,
                zbiory=" ".join(dss),
                pipelines=" ".join(pipes),
                trial_epochs=trial_epochs,
            )
        )
    m = pd.DataFrame(rows)
    m["godz_cpu"] = m.trial_epochs / rate / 3600
    m.to_csv(TAB / "matrix.csv", index=False)
    phase = m[m.skrypt == "run_unified.py"].copy()
    phase["grupa"] = phase.run.str.extract(r"^(session|within|cross|pooled|norm)")[0].fillna(
        "multiclass"
    )
    phase.loc[phase.config.str.contains("class"), "grupa"] = "multiclass"
    agg = (
        phase.groupby("grupa").agg(runy=("run", "size"), godz_cpu=("godz_cpu", "sum")).reset_index()
    )
    agg.to_csv(TAB / "matrix_phases.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.2, 2.4))
    ax.barh(agg.grupa, agg.godz_cpu, color="#4477aa")
    for y, (h, n) in enumerate(zip(agg.godz_cpu, agg.runy)):
        ax.text(h, y, f" {h:.0f} h ({n} runów)", va="center", fontsize=7)
    ax.set_xlabel("szacowane godziny CPU (Mac, EEGNet/Shallow; metody klasyczne pomijalne)")
    save(fig, "matrix_time")
    return m, agg, cmds


def runtime_rate():
    """Trial-epochs per second of EEGNet on the local CPU, from run.log lines of earlier runs."""
    obs = [
        ("bci_iv_2a", 1086, 30, 5, 2592 * 0.7),
        ("bci_iv_2b", 3350, 30, 5, 6520 * 0.7),
        ("bci_iv_2a", 1073, 30, 5, 2592 * 0.7),
        ("bci_iv_2b", 2641, 30, 5, 6520 * 0.7),
    ]
    rates = [n_outer * tr * ep / s for _, s, ep, n_outer, tr in obs]
    return float(np.median(rates)), rates


# ---------------------------------------------------------------- preview results (real 2a/2b, classical)
def preview():
    P = REPO / "results/preview"
    if not P.exists():
        return None
    res = {}

    def load(name):
        f = P / name / "per_subject.csv"
        if not f.exists():
            return None
        p = pd.read_csv(f)
        p["pipeline"] = p.pipeline.astype(str).str.split("|").str[0]
        p["run"] = name
        return p

    runs = {n: load(n) for n in [d.name for d in P.iterdir() if d.is_dir()]}
    runs = {k: v for k, v in runs.items() if v is not None}
    res["runs"] = sorted(runs)
    # EOG ablation, session protocol
    order = [
        "session_no_eog",
        "session_highpass",
        "session_regression_eog",
        "session_wb_no_eog",
        "session_wb_highpass",
        "session_wb_regression_eog",
    ]
    lab = {
        "session_no_eog": "7-30 none",
        "session_highpass": "7-30 highpass",
        "session_regression_eog": "7-30 regresja",
        "session_wb_no_eog": "0,5-30 none",
        "session_wb_highpass": "0,5-30 highpass",
        "session_wb_regression_eog": "0,5-30 regresja",
    }
    have = [o for o in order if o in runs]
    if have:
        df = pd.concat([runs[o] for o in have])
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
        for ax, ds in zip(axes, ("bci_iv_2a", "bci_iv_2b")):
            for j, pipe in enumerate(("csp_lda_k2", "ts_lr")):
                vals = [
                    df[(df.run == o) & (df.dataset == ds) & (df.pipeline == pipe)].acc.mean() * 100
                    for o in have
                ]
                ax.bar(
                    np.arange(len(have)) + (j - 0.5) * 0.38,
                    vals,
                    0.38,
                    label=pipe,
                    color=["#4477aa", "#ddaa33"][j],
                )
            ax.set_xticks(
                range(len(have)), [lab[o] for o in have], rotation=35, ha="right", fontsize=7
            )
            ax.set_title(f"{NAMES[ds]}: sesje T->E / 1-3 -> 4-5", fontsize=8)
            ax.axhline(50, color="0.4", ls=":")
            ax.set_ylim(45, 90)
        axes[0].set_ylabel("dokładność (%), średnia z 9 osób")
        axes[0].legend(fontsize=7)
        save(fig, "preview_eog_session")
        df.groupby(["run", "dataset", "pipeline"]).agg(
            acc=("acc", "mean"), kappa=("kappa", "mean")
        ).reset_index().to_csv(TAB / "preview_session.csv", index=False)
    # EOG-only control
    vf = P / "session_regression_eog/eog_control"
    if (vf / "per_subject.csv").exists():
        e = pd.read_csv(vf / "per_subject.csv")
        fig, ax = plt.subplots(figsize=(5.0, 2.4))
        for j, (ds, g) in enumerate(e.groupby("dataset")):
            ax.scatter(
                np.full(len(g), j) + np.random.RandomState(j).uniform(-0.12, 0.12, len(g)),
                100 * g.acc,
                color=C[ds],
                s=14,
            )
            ax.hlines(100 * g.acc.mean(), j - 0.25, j + 0.25, color="k")
        thr = 100 * binomial_threshold(int(e.n_trials.median()))
        ax.axhline(thr, color="tab:red", ls="--", lw=1, label=f"próg p<0,05 per osoba ({thr:.0f}%)")
        ax.axhline(50, color="0.4", ls=":")
        ax.set_xticks(range(e.dataset.nunique()), [NAMES[d] for d in sorted(e.dataset.unique())])
        ax.set_ylabel("dokładność z samego EOG (%)")
        ax.legend(fontsize=7)
        save(fig, "preview_eog_only")
        pd.read_csv(vf / "verdict.csv").to_csv(TAB / "preview_eog_verdict.csv", index=False)
    # normalization ablation (LOSO)
    nm = [
        ("within_bnci_norm_none", "brak"),
        ("within_bnci_zscore", "z-score"),
        ("within_bnci_norm_ea", "EA"),
        ("within_bnci_norm_zscore_calib", "z-score, 20 prób"),
        ("within_bnci_norm_ea_calib", "EA, 20 prób"),
    ]
    nm = [(a, b) for a, b in nm if a in runs]
    if nm:
        fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.6), sharey=True)
        rows = []
        for ax, ds in zip(axes, ("bci_iv_2a", "bci_iv_2b")):
            for j, pipe in enumerate(("csp_lda_k2", "ts_lr")):
                vals = []
                for name, label in nm:
                    g = runs[name][(runs[name].dataset == ds) & (runs[name].pipeline == pipe)]
                    vals.append(100 * g.acc.mean())
                    rows.append(dict(run=label, dataset=ds, pipeline=pipe, acc=g.acc.mean(), n=len(g)))
                ax.bar(
                    np.arange(len(nm)) + (j - 0.5) * 0.38,
                    vals,
                    0.38,
                    label=pipe,
                    color=["#4477aa", "#ddaa33"][j],
                )
            ax.set_xticks(range(len(nm)), [b for _, b in nm], rotation=30, ha="right", fontsize=7)
            ax.set_title(f"{NAMES[ds]}: cross-subject LOSO", fontsize=8)
            ax.axhline(50, color="0.4", ls=":")
            ax.set_ylim(45, 80)
        axes[0].set_ylabel("dokładność na nowych osobach (%)")
        axes[0].legend(fontsize=7)
        save(fig, "preview_norm")
        pd.DataFrame(rows).to_csv(TAB / "preview_norm.csv", index=False)
    # binary vs 4 classes on 2a
    if "session_2a_binary22" in runs and "session_2a_4class" in runs:
        rows = []
        for name, k in (("session_2a_binary22", 2), ("session_2a_4class", 4)):
            for pipe, g in runs[name].groupby("pipeline"):
                itr = wolpaw_itr(g.acc.values, k)
                rows.append(
                    dict(
                        klasy=k,
                        pipeline=pipe,
                        acc=g.acc.mean(),
                        kappa=g.kappa.mean(),
                        itr=itr.mean(),
                        itr_lo=bootstrap_ci(itr)[0],
                        itr_hi=bootstrap_ci(itr)[1],
                    )
                )
        b = pd.DataFrame(rows)
        b.to_csv(TAB / "preview_multiclass.csv", index=False)
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.3))
        for ax, col, t in zip(
            axes, ("acc", "kappa", "itr"), ("dokładność", "kappa Cohena", "ITR bit/decyzję")
        ):
            for j, k in enumerate((2, 4)):
                g = b[b.klasy == k]
                ax.bar(
                    np.arange(len(g)) + (j - 0.5) * 0.38,
                    g[col],
                    0.38,
                    label=f"{k} klasy",
                    color=["#4477aa", "#ee6677"][j],
                )
            ax.set_xticks(range(len(g)), g.pipeline, fontsize=7)
            ax.set_title(t, fontsize=8)
        axes[0].legend(fontsize=7)
        save(fig, "preview_multiclass")
    return res


if __name__ == "__main__":
    info = {}
    info["legacy"] = legacy()
    caches()
    protocols()
    info["sd_diff"] = stats_methods(W / "cmp_eegnet_eog") if (W / "cmp_eegnet_eog").exists() else {}
    typing_fig()
    rate, rates = runtime_rate()
    info["rate"], info["rates"] = rate, rates
    m, agg, cmds = matrix(rate)
    info["n_cmds"] = len(cmds)
    info["preview"] = preview()
    info["cache_used"] = {f"{a}|{b}": v for (a, b), v in CACHE_USED.items()}
    json.dump(info, open(TAB / "info.json", "w"), indent=1, default=str)
    print(json.dumps(info, indent=1, default=str)[:1500])
    print(agg)
