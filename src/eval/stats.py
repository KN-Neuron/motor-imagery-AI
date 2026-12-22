"""
Subject-level statistics. The independent unit is the subject, never the epoch
or the seed. Average over seeds BEFORE calling these functions.
"""

from __future__ import annotations

import numpy as np
from scipy import optimize, stats


def binomial_threshold(n_trials: int, alpha: float = 0.05, chance: float = 0.5) -> float:
    """
    Smallest accuracy significantly above chance for ``n_trials`` (one-sided
    exact binomial, Combrisson & Jerbi 2015, J Neurosci Methods 250:126,
    doi:10.1016/j.jneumeth.2015.01.010). Returns np.inf if unreachable.
    """
    k = int(stats.binom.isf(alpha, n_trials, chance)) + 1  # P(X >= k) <= alpha
    return k / n_trials if k <= n_trials else float("inf")


def significant(n_correct, n_trials, alpha: float = 0.05, chance: float = 0.5) -> np.ndarray:
    """Per-subject exact binomial test P(X >= n_correct) < alpha, with the real n."""
    n_correct, n_trials = np.asarray(n_correct), np.asarray(n_trials)
    return stats.binom.sf(n_correct - 1, n_trials, chance) < alpha


def bootstrap_ci(values, stat=np.mean, n_boot: int = 10000, level: float = 0.95, seed: int = 0):
    """Percentile bootstrap CI resampling SUBJECTS with replacement."""
    v = np.asarray(values, float)
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(v), size=(n_boot, len(v)))
    boots = np.apply_along_axis(stat, 1, v[idx])
    a = (1 - level) / 2
    return float(np.quantile(boots, a)), float(np.quantile(boots, 1 - a))


def mean_ci(values, level: float = 0.95, small_n: int = 30, **boot_kw):
    """CI of the mean over subjects. Below ``small_n`` subjects a t interval (the percentile
    bootstrap covers about 89% instead of 95% at n = 9, simulation in docs/paper/AUDIT.md);
    from ``small_n`` on the percentile bootstrap, as before."""
    v = np.asarray(values, float)
    if len(v) < 2:
        return float(v.mean()), float(v.mean())
    if len(v) >= small_n:
        return bootstrap_ci(v, np.mean, level=level, **boot_kw)
    half = stats.t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return float(v.mean() - half), float(v.mean() + half)


def summarize(acc, n_correct=None, n_trials=None, seed: int = 0) -> dict:
    """Mean/median with bootstrap CIs and fractions above chance-threshold and 70%."""
    acc = np.asarray(acc, float)
    out = {
        "n_subjects": len(acc),
        "mean": acc.mean(), "mean_ci": mean_ci(acc, seed=seed),
        "median": float(np.median(acc)), "median_ci": bootstrap_ci(acc, np.median, seed=seed),
        "q25": float(np.quantile(acc, .25)), "q75": float(np.quantile(acc, .75)),
        "frac_ge_70": float((acc >= 0.70).mean()),
    }
    if n_correct is not None:
        out["frac_significant"] = float(significant(n_correct, n_trials).mean())
    return out


def paired_wilcoxon(a, b) -> dict:
    """Paired Wilcoxon signed-rank on the same subjects (two-sided)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        return {"mean_diff": 0.0, "p": 1.0, "diff_ci": (0.0, 0.0)}
    res = stats.wilcoxon(a, b)
    return {"mean_diff": float(d.mean()), "p": float(res.pvalue), "diff_ci": mean_ci(d)}


def n_correct_for_test(n_correct_mean) -> np.ndarray:
    """
    Integer correct count for the per-subject binomial test when ``n_correct`` is a mean over seeds.
    Rule: round DOWN, so a fractional correct trial never counts in the subject's favour (the test
    stays conservative). ``make_report.py`` keeps its own historical rounding.
    """
    return np.floor(np.asarray(n_correct_mean, float) + 1e-9).astype(int)


def rank_biserial_paired(a, b) -> float:
    """
    Matched-pairs rank-biserial correlation, the effect size of the Wilcoxon signed-rank test:
    (sum of ranks of positive differences - sum for negative) / total rank sum, zero differences
    dropped (Kerby 2014, Comprehensive Psychology 3, 11.IT.3.1, doi:10.2466/11.IT.3.1).
    Range -1..1; positive: a > b.
    """
    d = np.asarray(a, float) - np.asarray(b, float)
    d = d[~np.isclose(d, 0)]
    if not len(d):
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def above_chance(acc, chance: float = 0.5) -> dict:
    """Group-level test that subject accuracies exceed ``chance``: one-sided signed-rank."""
    acc = np.asarray(acc, float)
    if np.allclose(acc, chance):
        return {"median": float(np.median(acc)), "p": 1.0}
    res = stats.wilcoxon(acc - chance, alternative="greater")
    return {"median": float(np.median(acc)), "p": float(res.pvalue)}


def friedman(wide) -> dict:
    """Friedman test over the columns (conditions) of a subjects x conditions table without NaN."""
    cols = [np.asarray(wide[c], float) for c in wide.columns]
    if len(cols) < 3:
        raise ValueError("Friedman needs at least 3 conditions")
    res = stats.friedmanchisquare(*cols)
    return {"n_subjects": len(cols[0]), "k": len(cols), "chi2": float(res.statistic),
            "p": float(res.pvalue)}


def wolpaw_itr(acc, n_classes: int = 2) -> np.ndarray:
    """
    Bits per selection (Wolpaw et al. 2002, Clin Neurophysiol 113:767-791,
    doi:10.1016/S1388-2457(02)00057-3): log2 N + P log2 P + (1 - P) log2((1 - P) / (N - 1)).
    Assumes equiprobable classes and errors spread evenly over the wrong classes. Accuracies at or
    below chance give 0 (the formula is not meaningful there).
    """
    p = np.clip(np.asarray(acc, float), 0.0, 1.0)
    n = float(n_classes)
    with np.errstate(divide="ignore", invalid="ignore"):
        bits = (np.log2(n) + np.where(p > 0, p * np.log2(p), 0.0)
                + np.where(p < 1, (1 - p) * np.log2((1 - p) / (n - 1)), 0.0))
    return np.where(p > 1.0 / n, bits, 0.0)


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, out, running = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def paired_power(delta: float, sd_diff: float, n: int, alpha: float = 0.05,
                 alternative: str = "two-sided") -> float:
    """Power of a paired (or one-sample) t-test on ``n`` subjects for a true mean difference
    ``delta`` with SD ``sd_diff`` of the per-subject differences (noncentral t).
    ``alternative``: "two-sided" or "greater" (one-sided, delta > 0)."""
    df, nc = n - 1, delta / sd_diff * np.sqrt(n)
    if alternative == "greater":
        return float(stats.nct.sf(stats.t.isf(alpha, df), df, nc))
    tcrit = stats.t.isf(alpha / 2, df)
    return float(stats.nct.sf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc))


def n_subjects_paired(sd_diff: float, delta: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Subjects needed for a paired t-test to detect mean difference ``delta``
    given SD of the per-subject differences (noncentral t, two-sided)."""
    for n in range(3, 2000):
        if paired_power(delta, sd_diff, n, alpha) >= power:
            return n
    return -1


def mde_paired(sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8,
               alternative: str = "two-sided") -> float:
    """Minimal detectable effect: the smallest true mean difference that a paired (or one-sample)
    t-test on ``n`` subjects finds with probability ``power``, given the SD of the per-subject
    differences. For a non-significant result it says which effects the data could have ruled
    out. The signed-rank test used in the paper has asymptotic efficiency about 0.95 relative to t
    for normal data, so its MDE is slightly larger."""
    if not np.isfinite(sd_diff) or sd_diff <= 0 or n < 2:
        return float("nan")
    f = lambda d: paired_power(d, sd_diff, n, alpha, alternative) - power  # noqa: E731
    hi = sd_diff / np.sqrt(n)            # noncentrality 1; doubled until the power is reached
    while f(hi) < 0:
        hi *= 2
    return float(optimize.brentq(f, 1e-9 * sd_diff, hi))


def tost_paired(a, b, margin: float, alpha: float = 0.05) -> dict:
    """Equivalence test for paired data: two one-sided t-tests (Schuirmann 1987, J Pharmacokinet
    Biopharm 15:657-680, doi:10.1007/BF01068419; Lakens 2017, Soc Psychol Personal Sci 8:355-362,
    doi:10.1177/1948550617697177). H0: |mean(a - b)| >= margin; a small ``p`` means the mean
    difference lies within +-margin. ``ci`` is the (1 - 2 alpha) t interval whose inclusion in
    +-margin is the same decision; ``bound`` is the smallest margin equivalence would hold at."""
    d = np.asarray(a, float) - np.asarray(b, float)
    n, m = len(d), float(d.mean())
    se = d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    if not np.isfinite(se) or se == 0:
        p = 0.0 if abs(m) < margin else 1.0
        return {"mean_diff": m, "p": p, "ci": (m, m), "bound": abs(m)}
    p_lo = stats.t.sf((m + margin) / se, n - 1)      # H0: diff <= -margin
    p_hi = stats.t.cdf((m - margin) / se, n - 1)     # H0: diff >= +margin
    half = stats.t.isf(alpha, n - 1) * se
    return {"mean_diff": m, "p": float(max(p_lo, p_hi)), "ci": (m - half, m + half),
            "bound": float(max(abs(m - half), abs(m + half)))}
