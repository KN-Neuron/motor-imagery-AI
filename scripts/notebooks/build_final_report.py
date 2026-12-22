# ruff: noqa: E501  (notebook cell sources: long plotting lines are kept as written in the cells)
"""Build notebooks/final_report.ipynb: the whole study in one notebook, from results only.

    python scripts/notebooks/build_final_report.py notebooks/final_report.ipynb
    cd notebooks && jupyter nbconvert --to notebook --execute --inplace final_report.ipynb

The notebook trains nothing and reads no raw EEG: every figure and table comes from results/
(written by make paper and make post-hoc). The plotting code follows notebooks/motor_imagery.ipynb
(the detailed notebook: data, pipeline, every analysis); this one keeps the line of argument.
"""
import sys

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))   # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))    # noqa: E731

md(r"""
# Czy dekoder wyobrażenia ruchu czyta mózg, czy oczy?

**Raport końcowy projektu motor-imagery-AI (KN Neuron, grudzień 2026).** Ten notebook opowiada całe
badanie od pytania do wniosków: co sprawdzaliśmy, na jakich danych, jak i co wyszło. Niczego nie
trenuje; wszystkie liczby i wykresy czyta z gotowych wyników w `results/`.

Szczegóły każdego kroku (surowe dane, pipeline pokazany na jednej próbie, wszystkie analizy
pomocnicze) są w `notebooks/motor_imagery.ipynb`. Plany testów zapisane przed analizami:
`docs/paper/HYPOTHESES.md`; metody: `docs/paper/METHODS.md`.

**Spis treści**
1. Najważniejsze w pięciu zdaniach
2. Skąd pytanie: 84% na PhysioNet
3. Dane: pięć zbiorów, różne położenie wskazówki
4. Jak badaliśmy: pipeline, protokoły, modele, hipotezy
5. Wyniki
   - 5.1 Ile daje EEG, a ile same oczy
   - 5.2 Testy konfirmacyjne H1–H4
   - 5.3 Dowód 1: kierunek celu decyduje (PhysioNet, Stieger2021)
   - 5.4 Dowód 2: oczy znają klasę także przy wskazówce na środku (2a, Dreyer2023)
   - 5.5 Dowód 3: czy dekodery EEG z tego korzystają (usuwanie oka, pasma)
   - 5.6 Dowód 4: gdzie patrzą dekodery (wzorce przestrzenne)
   - 5.7 Pułapki metodyczne, które znaleźliśmy po drodze
   - 5.8 Czy wyniki są odporne
6. Wnioski, ograniczenia, co dalej
7. Jak to odtworzyć i gdzie co leży
""")

code(r"""
import json, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, mne
from IPython.display import Markdown, display

REPO = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "results" / "paper").exists())
sys.path[:0] = [str(REPO), str(REPO / "scripts")]
from confirmatory_tests import per_subject as _per_subject   # the selection of the confirmatory tests
from src.eval.stats import mean_ci                           # t interval below 30 subjects, else bootstrap
mne.set_log_level("ERROR"); warnings.filterwarnings("ignore")

RES = REPO / "results"; R = RES / "paper"
DS = {"physionet": "PhysioNet", "bci_iv_2a": "BCI IV 2a", "bci_iv_2b": "BCI IV 2b",
      "dreyer2023": "Dreyer2023", "stieger2021": "Stieger2021"}
COL = {"bci_iv_2a": "#257de0", "bci_iv_2b": "#f47230", "physionet": "#00b894",
       "dreyer2023": "#f2a600", "stieger2021": "#ee7fac"}   # validated categorical slots 1-5
PIPE = {"csp_lda_k2": "CSP+LDA", "ts_lr": "TS+LR", "fbcsp_mu_beta": "FBCSP μ/β", "eegnet": "EEGNet",
        "shallow": "ShallowNet", "binned_mean_lda": "średnie ampl. + LDA", "heog_lda": "F7−F8 + LDA"}
ORDER = ["CSP+LDA", "TS+LR", "FBCSP μ/β", "EEGNet", "ShallowNet"]
GREY, INK, PALE = "#8a8a8a", "#191919", "#eef1f4"
EEG_C, EYE_C, WIDE_C = "#257de0", "#f47230", "#6a4ce2"
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "font.size": 10, "legend.frameon": False})
pd.set_option("display.precision", 3); pd.set_option("display.max_colwidth", None)
rng = np.random.RandomState(0)

def ps(path, pipeline=None, dataset=None, **eq):
    # accuracy per subject (seeds averaged) from <path>/per_subject.csv
    return _per_subject(Path(path), pipeline, dataset, **eq)

def m_ci(x):
    x = np.asarray(x, float); lo, hi = mean_ci(x); return x.mean(), lo, hi

def trials_acc(f):
    # per-trial predictions -> accuracy per subject (seeds averaged)
    t = pd.read_csv(f); return t.groupby(["subject_uid", "seed"]).correct.mean().groupby(level=0).mean()

def ci_txt(lo, hi, k=100):
    return f"{k * lo:.1f}–{k * hi:.1f}"
""")

# ---------------------------------------------------------------- 1
md(r"""
## 1. Najważniejsze w pięciu zdaniach

1. **Wynik 84% na PhysioNet pochodził głównie z oczu, nie z wyobrażenia ruchu.** Dwa kanały
   czołowo-skroniowe (F7, F8) poniżej 4 Hz dają 77–81%, a ten sam wskaźnik przy celu u góry / u dołu
   daje 50%. Powtórzyliśmy to na niezależnym zbiorze (Stieger2021, 62 osoby).
2. **Oczy niosą informację o klasie także wtedy, gdy wskazówka jest na środku ekranu:** w 2a sam EOG
   daje 66% (9/9 osób), w Dreyer2023 62% (80 osób), od ok. 0,25 s po strzałce, czyli z opóźnieniem
   sakkady.
3. **Klasyczne dekodery EEG (kanały ruchowe, pasmo 7–30 Hz) z tego prawie nie korzystają:**
   usunięcie oka (regresja albo ICA) zmienia ich trafność o mniej niż 1,5 pp. Uczciwy poziom
   wyobrażenia ruchu między osobami to ok. 63–65% na PhysioNet.
4. **Dekodery szerokopasmowe korzystają:** model „84%” patrzy na boczne kanały czołowe, a w Dreyer2023
   usunięcie oka przez ICA zabiera takiemu dekoderowi 10 pp.
5. **Po drodze trafiliśmy na trzy pułapki,** które mogą zmylić każdego, kto to sprawdza: filtr
   zero-fazowy przenosi sakkadę w czasie przed wskazówkę, regresja EOG potrafi po cichu zniszczyć
   sygnał, a w PhysioNet klasy w kolejnych próbach są naprzemienne (75%).
""")

# ---------------------------------------------------------------- 2
md(r"""
## 2. Skąd pytanie: 84% na PhysioNet

Projekt zaczął się od pipeline’u (`train.py`), który na zbiorze PhysioNet EEGMMIDB (lewa vs prawa
pięść, 64 kanały) dawał **84% na osobach niewidzianych w treningu**. To dużo więcej niż typowe
wyniki w literaturze dla podziału po osobach (ok. 60–70%). Pipeline nie miał wycieku między osobami,
więc pytanie brzmiało: **co właściwie ten model rozpoznaje?**

W PhysioNet cel pojawia się **z lewej albo z prawej strony ekranu**. Osoba, która na niego spojrzy,
porusza oczami w stronę klasy. Ruch oczu daje duży, wolny sygnał elektryczny, najsilniejszy na
kanałach czołowo-skroniowych (F7, F8). Jeśli model to wyłapie, „rozpoznaje” klasę bez udziału kory
ruchowej.

Poniżej te same osoby (106) i ten sam protokół (N-LNSO, opis w części 4) w różnych ustawieniach
(runy eksploracyjne z października, `results/final`):
""")
code(r"""
F = RES / "final"
ORIG = [("pierwotne ustawienie: 64 kanały, 0,5–45 Hz, od wskazówki (EEGNet)", F / "legacy_wideband", "eegnet|zscore_subject_channel", WIDE_C),
        ("tylko F7 i F8 poniżej 4 Hz (EEGNet)", F / "legacy_eye_heog", "eegnet|zscore_subject_channel", EYE_C),
        ("tylko różnica F7 − F8, liniowo (LDA)", F / "legacy_eye_heog", "heog_lda|zscore_subject_channel", EYE_C),
        ("21 kanałów ruchowych, oko wyregresowane, 7–30 Hz, 0,5–4 s (EEGNet)", F / "mi_reg_mu_beta_nocue", "eegnet|zscore_subject_channel", EEG_C)]
fig, ax = plt.subplots(figsize=(10, 2.9))
for i, (lab, run, pipe, c) in enumerate(ORIG):
    t = pd.read_csv(run / "per_subject.csv"); a = t[t.pipeline == pipe].acc
    m, lo, hi = m_ci(a)
    ax.barh(i, 100 * m, color=c, height=.6); ax.errorbar(100 * m, i, xerr=[[100 * (m - lo)], [100 * (hi - m)]], color=INK, capsize=3)
    ax.text(100 * hi + 1, i, f"{100 * m:.1f}%  (n = {len(a)})", va="center", fontsize=9)
ax.set_yticks(range(len(ORIG)), [o[0] for o in ORIG], fontsize=9); ax.invert_yaxis()
ax.axvline(50, color=INK, lw=.8, ls=":"); ax.set_xlim(45, 95); ax.set_xlabel("trafność na nowych osobach [%], 95% CI")
ax.grid(axis="y", visible=False); plt.tight_layout(); plt.show()
""")
md(r"""
- Dwa kanały przy oczach, bez żadnego kanału ruchowego, dają prawie tyle co pełny model (81% wobec 84%).
- Po regresji kanałów czołowych model na kanałach ruchowych w paśmie rytmów mu/beta ma ok. 67%.

To była poszlaka, nie dowód: PhysioNet nie ma kanałów EOG, a F7/F8 rejestrują też czołowe EEG. Stąd
właściwe badanie (części 3–5): **czy i kiedy dekodery MI korzystają z oczu, na zbiorach z prawdziwym
EOG i z różnym położeniem wskazówki**, z hipotezami zapisanymi przed runem.
""")

# ---------------------------------------------------------------- 3
md(r"""
## 3. Dane: pięć zbiorów, różne położenie wskazówki

| zbiór | osoby | kanały | wskazówka | kanały oka | rola w badaniu |
|---|---|---|---|---|---|
| **PhysioNet EEGMMIDB** (Schalk i in. 2004) | 105 (4 wykluczone wg Koellod 2023) | 64 | cel **z boku** ekranu; w innych runach **u góry / u dołu** (ręce/stopy) | brak (proxy: F7 − F8) | źródło 84%; naturalna kontrola kierunku |
| **BCI Competition IV 2a** | 9 | 22 | strzałka **na środku** | 3 EOG | prawdziwe EOG, mało osób |
| **BCI Competition IV 2b** | 9 | 3 bipolarne | strzałka **na środku** | 3 EOG | jw. |
| **Dreyer2023** (Dreyer i in. 2023) | 80 (7 z 87 oznaczonych przez autorów jako wadliwe) | 27 | strzałka **na środku** 0–1,25 s, potem **pasek z boku** | 3 EOG (bipolarne VEOG, HEOG) | prawdziwe EOG, duża próba |
| **Stieger2021** (Stieger i in. 2021) | 62 (sesja 1) | 62 | cel **na brzegu ekranu** (lewo/prawo albo góra/dół) 2 s przed kursorem | brak (proxy: F7 − F8) | niezależna replikacja kontroli kierunku |

Zbiory odrzucone po przejrzeniu (Lee2019, Cho2017, Shin2017A, Liu2024): brak EOG, dane już
oczyszczone z oka albo pacjenci; szczegóły w `docs/paper/HYPOTHESES.md`.

**Dlaczego położenie wskazówki jest kluczowe:** jeśli oko „zna” klasę tylko dlatego, że patrzy na
cel z boku, efekt powinien być duży w PhysioNet i Stieger2021 (lewo/prawo), zniknąć przy celu
u góry / u dołu, a przy strzałce na środku być mały albo żaden.
""")
code(r"""
# schematic of the trial timelines (from the dataset descriptions; not data)
fig, ax = plt.subplots(figsize=(11, 2.8))
TL = [("PhysioNet", [(0, 4, "cel z boku ekranu, wyobrażenie", EYE_C)]),
      ("BCI IV 2a / 2b", [(-2, 0, "krzyżyk", PALE), (0, 1.25, "strzałka (środek)", EEG_C), (1.25, 4, "wyobrażenie", PALE)]),
      ("Dreyer2023", [(-2, 0, "krzyżyk", PALE), (0, 1.25, "strzałka (środek)", EEG_C), (1.25, 4, "pasek z boku (feedback)", EYE_C)]),
      ("Stieger2021", [(-2, 0, "cel na brzegu (analizowane okno)", EYE_C), (0, 4, "kursor sterowany EEG", PALE)])]
for i, (name, segs) in enumerate(TL):
    for a, b, lab, c in segs:
        ax.barh(i, b - a, left=a, color=c, height=.55, edgecolor="white")
        ax.text((a + b) / 2, i, lab, ha="center", va="center", fontsize=8,
                color="white" if c in (EYE_C, EEG_C) else INK)
ax.axvline(0, color=INK, lw=1); ax.set_yticks(range(len(TL)), [t[0] for t in TL]); ax.invert_yaxis()
ax.set_xlabel("czas względem wskazówki [s]  (pomarańczowy: bodziec z boku, niebieski: bodziec na środku)")
ax.grid(axis="y", visible=False); ax.set_xlim(-2.2, 4.2); plt.tight_layout(); plt.show()
""")

# ---------------------------------------------------------------- 4
md(r"""
## 4. Jak badaliśmy

### 4.1 Jeden pipeline dla wszystkich zbiorów

Każdy zbiór przechodzi przez ten sam kod (`src/datasets`), w tej kolejności:

1. **referencja** (natywna zbioru);
2. **usuwanie oka** (wariant eksperymentu): brak, filtr górnoprzepustowy 1 Hz, regresja EOG (`EOGRegression`,
   MNE) albo ICA (składowe skorelowane z EOG);
3. **montaż**: główny `bipolar3` (FC3−CP3, FCz−CPz, FC4−CP4: trzy kanały nad korą ruchową, dostępne
   we wszystkich zbiorach z EOG), warianty: 22 wspólne kanały, wszystkie kanały;
4. **filtr pasmowy** FIR: główne pasmo 7–30 Hz (rytmy mu i beta), warianty 0,5–30 / 0,5–45 Hz i pasma
   wąskie; zero-fazowy albo przyczynowy (minimalnofazowy);
5. **próbkowanie** 160 Hz, **epoki** względem wskazówki (główne okno 0,5–4 s);
6. **normalizacja** z-score per osoba i kanał (bez etykiet).

Kanały EOG nigdy nie trafiają do danych dekodera (sprawdza to test i kontrola w czasie działania).

### 4.2 Protokoły ewaluacji (zawsze na danych, których model nie widział)

- **sesja → sesja** (ta sama osoba, trening na wcześniejszej sesji, test na późniejszej): 2a, 2b, Dreyer2023;
- **między osobami**: N-LNSO w PhysioNet i Stieger2021 (5 foldów, każda osoba testowana raz, model nigdy
  jej nie widział; wewnątrz treningu osobny zbiór walidacyjny osób), LOSO w 2a/2b;
- dodatkowo: wszystkie zbiory razem (pooled) i transfer PhysioNet → 2a/2b.

### 4.3 Modele

CSP+LDA, TS+LR (przestrzeń styczna macierzy kowariancji + regresja logistyczna), FBCSP μ/β, EEGNet,
ShallowConvNet; do kontroli oka: klasyfikator na samych kanałach EOG (albo na F7 − F8) i liniowy model
na średnich amplitudach w 8 przedziałach czasu. Sieci: 50 epok, early stopping na walidacji (patience 10),
L2 1e-4, 5 ziaren. Jednostką statystyczną jest osoba (ziarna uśrednione per osoba), CI 95% po osobach.

### 4.4 Hipotezy zapisane przed runem (tag `paper-frozen-v2`)

| | hipoteza | test |
|---|---|---|
| **H1** | sam EOG rozpoznaje lewa/prawa powyżej 50% (2a, 2b) | Wilcoxon jednostronny |
| **H2** | regresja EOG obniża trafność EEGNet (2a, 2b) | Wilcoxon jednostronny, sparowany |
| **H3** | wycięcie 0–0,5 s po wskazówce kosztuje więcej w PhysioNet (wskazówka z boku) niż w 2a/2b (środek) | Mann-Whitney jednostronny |
| **H4** | F7 − F8 rozpoznaje lewa/prawa lepiej niż ręce/stopy u tych samych osób PhysioNet | Wilcoxon jednostronny, sparowany |

Sześć testów, korekta Holma na całą rodzinę. Wszystko inne w tym notebooku jest **analizą opisową albo
post hoc**, oznaczoną w `HYPOTHESES.md`; tam, gdzie się dało (Dreyer2023, Stieger2021, naprzemienność
klas, wrażliwość na podział), plan zapisaliśmy przed analizą danych.

**Kontrola zerowa:** te same protokoły z losowo pomieszanymi etykietami treningowymi. Żadna z 16 komórek
nie wskazała wycieku informacji z testu (część 5.8).
""")

# ---------------------------------------------------------------- 5.1
md(r"""
## 5. Wyniki

### 5.1 Ile daje EEG, a ile same oczy

Dla każdego zbioru: trafność głównych dekoderów EEG (kanały ruchowe, 7–30 Hz, bez usuwania oka) i
trafność klasyfikatora, który widzi **tylko sygnał oka** (kanały EOG albo F7 − F8). Średnia po osobach,
95% CI.
""")
code(r"""
ROWS = []   # (dataset, kind, label, series of per-subject accuracy)
add = lambda ds, kind, lab, s: ROWS.append((ds, kind, lab, s))
for p in ("ts_lr", "eegnet"):
    add("physionet", "EEG", f"EEG {PIPE[p]} (N-LNSO)", ps(R / "within_bipolar3_highpass_physionet", p, "physionet"))
add("physionet", "84%", "„84%”: EEGNet, 64 kan., 0,5–45 Hz, od wskazówki", trials_acc(RES / "class_alternation" / "wide_trials_eegnet.csv"))
add("physionet", "oko", "oko: F7 − F8, 0,5–4 Hz (N-LNSO)", ps(R / "hands_feet_control", "heog_lda", task="left_right", band="0.5-4", tmin=0.0))
for ds in ("bci_iv_2a", "bci_iv_2b"):
    for p in ("ts_lr", "eegnet"):
        add(ds, "EEG", f"EEG {PIPE[p]} (sesja → sesja)", ps(R / "session_bipolar3_no_eog", p, ds))
    add(ds, "oko", "oko: 3 kanały EOG (LOSO, filtr przyczynowy)", ps(RES / "h1_causal" / "eog_control_loso", dataset=ds))
for p in ("ts_lr", "eegnet"):
    add("dreyer2023", "EEG", f"EEG {PIPE[p]} (sesja → sesja)", ps(RES / "dreyer2023" / "session_no_eog", p, "dreyer2023"))
add("dreyer2023", "oko", "oko: VEOG + HEOG, 0–1,25 s (filtr przyczynowy)", ps(RES / "dreyer2023" / "eog_central_bip_causal", dataset="dreyer2023"))
st = pd.read_csv(RES / "stieger2021" / "per_subject.csv")
add("stieger2021", "EEG", "EEG TS+LR, 22 kan. (okno celu, N-LNSO)", st.query("task == 'left_right' and pipeline == 'ts_lr'").set_index("subject_uid").acc)
add("stieger2021", "oko", "oko: F7 − F8 (okno celu, N-LNSO)", st.query("task == 'left_right' and pipeline == 'heog_lda'").set_index("subject_uid").acc)

KC = {"EEG": EEG_C, "oko": EYE_C, "84%": WIDE_C}
fig, ax = plt.subplots(figsize=(11, 7)); y = 0; ticks = []; heads = []; summary = []
for ds in DS:
    heads.append(len(ticks)); ticks.append((y, DS[ds])); y += 1
    for d, kind, lab, s in [r for r in ROWS if r[0] == ds]:
        m, lo, hi = m_ci(s)
        ax.errorbar(100 * m, y, xerr=[[100 * (m - lo)], [100 * (hi - m)]], fmt="o", color=KC[kind], ms=7, lw=2, capsize=3)
        ax.text(100 * hi + .8, y, f"{100 * m:.1f}%", va="center", fontsize=8.5)
        ticks.append((y, lab)); summary.append(dict(zbiór=DS[ds], co=lab, n=len(s), trafność=round(100 * m, 1), CI=ci_txt(lo, hi)))
        y += 1
    y += .4
ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=8.5); ax.set_ylim(y - .4, -.7)
for i in heads: ax.get_yticklabels()[i].set_fontweight("bold"); ax.get_yticklabels()[i].set_fontsize(10)
ax.axvline(50, color=INK, lw=.8, ls=":"); ax.set_xlim(44, 92); ax.set_xlabel("trafność lewa vs prawa [%], 95% CI po osobach")
for k, c in KC.items(): ax.scatter([], [], color=c, label={"EEG": "dekoder EEG, kanały ruchowe 7–30 Hz", "oko": "tylko sygnał oka", "84%": "pierwotne ustawienie „84%”"}[k])
ax.legend(loc="lower right", fontsize=8.5); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
pd.DataFrame(summary)
""")
md(r"""
- **Tam, gdzie cel jest z boku (PhysioNet, Stieger2021), sygnał oka dorównuje EEG albo je przewyższa.**
  W PhysioNet dwa kanały przy oczach dają 77%, więcej niż każdy dekoder EEG na kanałach ruchowych (63–65%);
  w Stieger2021 w oknie, gdy widać tylko cel, oko daje 60%, a kanały ruchowe 51%.
- **Przy strzałce na środku oko też coś wie:** 2a 66%, Dreyer2023 62%; w 2b słabiej (55%).
- Dekodery EEG na kanałach ruchowych: PhysioNet ok. 63–65%, 2a ok. 63–68%, 2b ok. 77%, Dreyer2023
  52–62% (EEGNet w Dreyer2023 przy przejściu z kalibracji na sesje online prawie nie działa). To są realistyczne poziomy dekodowania wyobrażenia ruchu.

Samo to, że oko zna klasę, nie znaczy jeszcze, że dekoder EEG z tego korzysta. To rozstrzygają części 5.3–5.6.
""")

# ---------------------------------------------------------------- 5.2
md(r"""
### 5.2 Testy konfirmacyjne H1–H4

Wynik zaplanowanej rodziny sześciu testów (korekta Holma), dokładnie tak, jak był zapisany przed runem
(filtr zero-fazowy). Obok: ten sam test z filtrem przyczynowym (analiza wrażliwości po fakcie, część 5.7).
""")
code(r"""
cf = pd.read_csv(R / "confirmatory" / "confirmatory.csv")
h1c = pd.read_csv(RES / "h1_causal" / "confirmatory" / "confirmatory.csv").query("hypothesis == 'H1'")
h3c = pd.read_csv(RES / "h3_causal" / "confirmatory" / "confirmatory.csv").query("hypothesis == 'H3'")
causal = pd.concat([h1c, h3c]).set_index(["hypothesis", "dataset"])
WHAT = {"H1": "sam EOG > 50%", "H2": "regresja EOG obniża EEGNet", "H3": "spadek bez 0–0,5 s: PhysioNet > 2a/2b",
        "H4": "F7−F8: lewa/prawa > ręce/stopy"}
rows = []
for r in cf.itertuples():
    c = causal.loc[(r.hypothesis, r.dataset)] if (r.hypothesis, r.dataset) in causal.index else None
    rows.append({"": r.hypothesis, "hipoteza": WHAT[r.hypothesis], "zbiór": {**DS, "physionet vs bnci": "PhysioNet vs 2a+2b"}.get(r.dataset, r.dataset), "n": r.n,
                 "efekt [pp]": round(100 * r.effect, 1), "95% CI": ci_txt(r.ci_lo, r.ci_hi), "p Holma": f"{r.p_holm:.2g}",
                 "wynik": "POTWIERDZONA" if r.significant else "nie",
                 "filtr przyczynowy: efekt, p": "" if c is None else f"{100 * c.effect:.1f} pp, p = {c.p:.2g}"})
pd.DataFrame(rows)
""")
md(r"""
Efekt H1 to trafność minus 50 pp; H2: trafność bez usuwania minus z regresją; H3: różnica spadków
(PhysioNet minus 2a+2b); H4: lewa/prawa minus ręce/stopy.

- **H4 potwierdzona bardzo silnie:** +27,6 pp, rank-biserial 0,98, p Holma ~10⁻¹⁷.
- **H1:** w 2a efekt 9 pp, ale przy 9 osobach p = 0,051 i po Holmie nieistotne. Z filtrem przyczynowym
  ten sam test daje 66% i p = 0,002 (wszystkie 9 osób powyżej 50%): filtr zero-fazowy zaniżał wynik
  (część 5.7). W 2b brak efektu.
- **H2 i H3 zerowe:** regresja EOG nie obniża EEGNet, a pierwsze pół sekundy nie kosztuje więcej
  w PhysioNet. Wyjaśnienie w części 5.5: dekodery w 7–30 Hz na kanałach ruchowych nie korzystają z oka.
""")

# ---------------------------------------------------------------- 5.3
md(r"""
### 5.3 Dowód 1: kierunek celu decyduje (PhysioNet i Stieger2021)

Naturalna kontrola wewnątrz tych samych osób: w PhysioNet runy lewa/prawa mają cel **z boku**, a runy
ręce/stopy cel **u góry / u dołu**. Poziomy ruch oczu (F7 − F8) może zdradzać tylko lewo/prawo.
W Stieger2021 to samo: bloki lewo/prawo i góra/dół, okno 2 s, gdy cel już widać, a kursora jeszcze nie.
""")
code(r"""
hf = pd.read_csv(R / "hands_feet_control" / "per_subject.csv")
q = hf[(hf.pipeline == "heog_lda") & (hf.band == "0.5-4") & (hf.tmin == 0)].pivot_table(index="subject_uid", columns="task", values="acc") * 100
sp = st[st.pipeline == "heog_lda"].pivot_table(index="subject_uid", columns="task", values="acc") * 100
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
jit = lambda v: v + rng.uniform(-.8, .8, len(v))
for ax, (d, a, b, name, c) in zip(axs[:2], [(q, "hands_feet", "left_right", "PhysioNet (105 osób)", COL["physionet"]),
                                          (sp, "up_down", "left_right", "Stieger2021 (62 osoby)", COL["stieger2021"])]):
    ax.scatter(jit(d[a]), jit(d[b]), s=22, color=c, alpha=.8, edgecolor="white", lw=.6)
    ax.plot([20, 100], [20, 100], color=GREY, lw=1); ax.set_xlim(25, 100); ax.set_ylim(25, 100)
    ax.set_xlabel(("ręce/stopy" if a == "hands_feet" else "góra/dół") + ": cel u góry / u dołu [%]")
    ax.set_ylabel("lewa/prawa: cel z boku [%]")
    ax.set_title(f"{name}\nF7 − F8: wyżej dla lewo/prawo u {(d[b] > d[a]).mean():.0%} osób", fontsize=10)
tc = pd.read_csv(RES / "stieger2021" / "time_course.csv").query("pipeline == 'heog_lda'")
for task, c, lab in (("left_right", EYE_C, "cel lewo/prawo"), ("up_down", EEG_C, "cel góra/dół")):
    g = tc[tc.task == task].groupby("t0").acc; m = g.mean(); ci = np.array([mean_ci(v.values) for _, v in g])
    x = m.index + .125
    axs[2].fill_between(x, 100 * ci[:, 0], 100 * ci[:, 1], color=c, alpha=.18, lw=0); axs[2].plot(x, 100 * m, color=c, lw=2, marker="o", ms=4, label=lab)
axs[2].axhline(50, color=INK, lw=.8, ls=":"); axs[2].set_xlabel("czas [s] (−2 = pojawia się cel, 0 = rusza kursor)")
axs[2].set_ylabel("trafność F7 − F8 [%]"); axs[2].set_title("Stieger2021: F7 − F8 w czasie", fontsize=10); axs[2].legend(fontsize=8.5)
plt.tight_layout(); plt.show()
t = pd.read_csv(RES / "stieger2021" / "tests.csv").query("hypothesis == 'S1'")
display(Markdown(f"**Stieger2021, S1 (plan przed analizą):** lewo/prawo − góra/dół = {100 * t.effect.iloc[0]:.1f} pp "
                 f"(CI {ci_txt(t.ci_lo.iloc[0], t.ci_hi.iloc[0])}), p Holma = {t.p_holm.iloc[0]:.1g}."))
""")
md(r"""
- **PhysioNet:** F7 − F8 daje 77% dla lewa/prawa i 50% dla ręce/stopy; lewa/prawa wyżej u prawie
  każdej osoby (H4).
- **Stieger2021 (inne laboratorium, inny sprzęt, 62 osoby):** 60% wobec 49%, +11 pp. W czasie:
  zaraz po pojawieniu się celu wskaźnik jest na poziomie losowym, potem rośnie, gdy osoby przenoszą
  wzrok na cel; przy celu u góry / u dołu nie rośnie wcale. Kanały ruchowe są w tym oknie na poziomie
  losowym, więc to nie jest rozlane wyobrażenie ruchu.
- Kierunek celu, a nie samo zadanie, decyduje o tym, czy F7 − F8 coś wie: to podpis poziomych ruchów oczu.
""")

# ---------------------------------------------------------------- 5.4
md(r"""
### 5.4 Dowód 2: oczy znają klasę także przy wskazówce na środku (2a, Dreyer2023)

Klasyfikator na samych kanałach EOG w kolejnych oknach czasu. **Filtr przyczynowy** (żadna próbka
z przyszłości nie wpływa na okno), więc przed wskazówką musi być 50%.
""")
code(r"""
D = RES / "dreyer2023"; H1C = RES / "h1_causal"
def course(paths, ds):
    rows = []
    for t0, t1, path in paths:
        a = ps(path, dataset=ds); m, lo, hi = m_ci(a); rows.append(dict(x=(t0 + t1) / 2, m=100 * m, lo=100 * lo, hi=100 * hi))
    return pd.DataFrame(rows)
W_D = ["-0.5_-0.25", "-0.25_0.0", "0.0_0.25", "0.25_0.5", "0.5_0.75", "0.75_1.0", "1.0_1.25", "1.25_1.5", "1.5_2.0", "2.0_3.0", "3.0_4.0"]
W_B = ["-0.5_-0.25", "-0.25_0.0", "0.0_0.25", "0.25_0.5", "0.5_0.75", "0.75_1.0", "1.0_1.5", "1.5_2.0", "2.0_3.0", "3.0_4.0"]
split = lambda w: tuple(map(float, w.split("_")))
fig, axs = plt.subplots(1, 3, figsize=(15, 3.8), sharey=True)
for ax, (ds, W, pre_c, pre_z, n) in zip(axs, [("dreyer2023", W_D, D / "eog_bip_causal_t", D / "eog_bip_t", 80),
                                             ("bci_iv_2a", W_B, H1C / "eog_loso_causal_t", H1C / "eog_loso_zero_t", 9),
                                             ("bci_iv_2b", W_B, H1C / "eog_loso_causal_t", H1C / "eog_loso_zero_t", 9)]):
    ax.axvspan(0, 1.25, color=PALE, zorder=0)
    for pre, c, lab in ((pre_c, EEG_C, "filtr przyczynowy"), (pre_z, GREY, "filtr zero-fazowy (domyślny)")):
        tc_ = course([(*split(w), Path(f"{pre}{w}")) for w in W], ds)
        ax.fill_between(tc_.x, tc_.lo, tc_.hi, color=c, alpha=.15, lw=0); ax.plot(tc_.x, tc_.m, color=c, lw=2, marker="o", ms=4, label=lab)
    ax.axhline(50, color=INK, lw=.8, ls=":"); ax.axvline(0, color=INK, lw=.8)
    ax.set_title(f"{DS[ds]} ({n} osób), sam EOG", loc="left", fontsize=10); ax.set_xlabel("środek okna [s] od wskazówki")
axs[0].set_ylabel("trafność EOG-only [%]"); axs[0].legend(fontsize=8.5, loc="upper right")
plt.tight_layout(); plt.show()
""")
md(r"""
Szare tło: strzałka na środku ekranu (0–1,25 s); w Dreyer2023 potem pojawia się pasek z boku.

- **Dreyer2023 (80 osób):** 50% przed strzałką, **63–64% w 0,25–0,75 s** (opóźnienie typowe dla sakkady),
  drugi szczyt 60–61% po pojawieniu się bocznego paska.
- **2a:** 50% przed wskazówką, **73% w 0,25–0,5 s**. Mimo strzałki na środku oczy ruszają w stronę,
  którą ona wskazuje.
- **2b:** słabiej (ok. 55–60%), przy 9 osobach niepewne.
- **Szara krzywa** (filtr zero-fazowy, domyślny w większości pipeline’ów EEG) pokazuje „wiedzę” oka
  już przed wskazówką. To artefakt: symetryczne jądro filtra rozmazuje sakkadę w obie strony w czasie.
""")

# ---------------------------------------------------------------- 5.5
md(r"""
### 5.5 Dowód 3: czy dekodery EEG z tego korzystają?

Jeśli dekoder EEG używa sygnału oka, usunięcie oka powinno obniżyć jego trafność. Sprawdzamy dwiema
metodami (regresja EOG tam, gdzie przechodzi kontrolę jakości: 2a/2b; ICA: 2a i Dreyer2023) i dla
pięciu modeli, protokół sesja → sesja, kanały ruchowe, 7–30 Hz.
""")
code(r"""
rows = []
COMP = [("bci_iv_2a", "regresja EOG", R / "session_bipolar3_no_eog", R / "session_bipolar3_regression_eog"),
        ("bci_iv_2b", "regresja EOG", R / "session_bipolar3_no_eog", R / "session_bipolar3_regression_eog"),
        ("bci_iv_2a", "ICA", R / "session_bipolar3_no_eog", RES / "ica_eog" / "session_ica_bci_iv_2a"),
        ("dreyer2023", "ICA", D / "session_no_eog", RES / "ica_eog" / "session_ica_dreyer2023")]
for ds, meth, none, rem in COMP:
    for p in ("csp_lda_k2", "ts_lr", "fbcsp_mu_beta", "eegnet", "shallow"):
        d = 100 * (ps(rem, p, ds) - ps(none, p, ds)).dropna(); m, lo, hi = m_ci(d)
        rows.append(dict(ds=ds, meth=meth, model=PIPE[p], d=m, lo=lo, hi=hi))
E = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(10, 3.6))
for i, ((ds, meth), g) in enumerate(E.groupby(["ds", "meth"], sort=False)):
    for j, r in enumerate(g.itertuples()):
        x = i + (j - 2) * .14
        ax.plot([x, x], [r.lo, r.hi], color=COL[ds], lw=1.6); ax.scatter(x, r.d, color=COL[ds], s=26, zorder=3)
ax.axhspan(-2, 2, color=PALE, zorder=0); ax.axhline(0, color=INK, lw=.8)
ax.set_xticks(range(4), [f"{DS[ds]}\n{meth}" for ds, meth, *_ in COMP]); ax.set_ylabel("z usuwaniem − bez [pp]\n(5 modeli, 95% CI)")
ax.set_ylim(-9, 9); ax.grid(axis="x", visible=False); plt.tight_layout(); plt.show()
""")
md(r"""
Szare pasmo: ±2 pp. W każdej grupie pięć modeli, od lewej: CSP+LDA, TS+LR, FBCSP μ/β, EEGNet, ShallowNet.

- **Usunięcie oka zmienia trafność dekoderów EEG o mniej niż ok. 1,5 pp** we wszystkich zbiorach
  i obiema metodami. W Dreyer2023 (80 osób) wszystkie pięć modeli jest formalnie równoważnych
  z brakiem usuwania w granicy ±2 pp (TOST z Holmem).
- Dekodery wyobrażenia ruchu w 7–30 Hz na kanałach nad korą ruchową **nie korzystają w praktyce z oka**,
  choć oko zna klasę (5.4). Dlatego H2 i H3 wyszły zerowe.

**Pasma częstotliwości** (TS+LR, okno 0,5–4 s): gdzie jest informacja i co z niej zabiera usunięcie oka.
""")
code(r"""
bd = pd.read_csv(RES / "eeg_time_band" / "band.csv")
BANDS = ["delta", "theta", "mu", "beta", "gamma"]; BL = ["δ 1–4", "θ 4–8", "μ 8–13", "β 13–30", "γ 30–45"]
REM = {"bci_iv_2a": "regresja EOG", "bci_iv_2b": "regresja EOG", "dreyer2023": "ICA"}
fig, axs = plt.subplots(1, 4, figsize=(15, 3.5), sharey=True)
for ax, ds in zip(axs, ["physionet", "bci_iv_2a", "bci_iv_2b", "dreyer2023"]):
    for k, (rem, c) in enumerate((("none", EEG_C), ("removed", EYE_C))):
        g = bd[(bd.dataset == ds) & (bd.removal == rem) & (bd.pipeline == "ts_lr")]
        if g.empty: continue
        for j, b in enumerate(BANDS):
            a = g[g.band == b].acc; m, lo, hi = m_ci(a); x = j + (k - .5) * .36
            ax.bar(x, 100 * m, .34, color=c, label=("bez usuwania oka" if rem == "none" else REM[ds]) if j == 0 else None)
            ax.errorbar(x, 100 * m, [[100 * (m - lo)], [100 * (hi - m)]], color=INK, lw=1, capsize=2)
    ax.set_xticks(range(5), BL, fontsize=8); ax.axhline(50, color=INK, lw=.8, ls=":"); ax.set_ylim(40, 82)
    ax.set_title(DS[ds], loc="left"); ax.legend(fontsize=8)
axs[0].set_ylabel("trafność TS+LR [%]"); plt.tight_layout(); plt.show()
""")
md(r"""
- **Rytmy mu i beta niosą większość informacji** w każdym zbiorze i nie zmieniają się po usunięciu oka.
  To jest właściwy sygnał wyobrażenia ruchu (desynchronizacja rytmów nad korą ruchową).
- **Jedynym pasmem, które traci na usunięciu oka, jest delta (1–4 Hz):** Dreyer2023 −2,4 pp
  (p Holma = 0,01), 2b −5 pp (9 osób, nieistotne). Tam leży sygnał oka.
- Gamma usunięcie oka nie zmienia, więc to nie potencjał sakkadowy.
""")

# ---------------------------------------------------------------- 5.6
md(r"""
### 5.6 Dowód 4: gdzie patrzą dekodery

Wzorzec aktywacji modelu liniowego (Haufe i in. 2014: A = Cov(cechy) · w, a nie same wagi) pokazuje, z
których kanałów pochodzi sygnał, z którego model korzysta. Dwa modele uczone na wszystkich kanałach i
wszystkich osobach naraz, trafność z walidacji po osobach:
- **średnie amplitudy w 8 przedziałach czasu + LDA**: widzi wolne potencjały, w tym ruchy oczu;
- **CSP + LDA**: widzi moc rytmów, czyli klasyczny sygnał wyobrażenia ruchu.

Ciemniej = większy udział kanału.
""")
code(r"""
SPP = RES / "spatial_patterns"
P = pd.read_csv(SPP / "patterns.csv").query("fit == 'pooled'"); pool = pd.read_csv(SPP / "pooled.csv")
SHOW = [("physionet", "0.5-45 Hz, 0-4 s", "mean", "PhysioNet „84%”: 0,5–45 Hz, od wskazówki\nśrednie amplitudy"),
        ("physionet", "7-30 Hz, 0.5-4 s", "csp", "PhysioNet 7–30 Hz\nCSP"),
        ("dreyer2023", "0.5-45 Hz, 0.5-4 s", "mean", "Dreyer2023 0,5–45 Hz\nśrednie amplitudy"),
        ("dreyer2023", "0.5-45 Hz, 0.5-4 s, ICA", "mean", "Dreyer2023 0,5–45 Hz, po ICA\nśrednie amplitudy"),
        ("dreyer2023", "7-30 Hz, 0.5-4 s", "csp", "Dreyer2023 7–30 Hz\nCSP")]
mont = mne.channels.make_standard_montage("standard_1005")
fig, axs = plt.subplots(1, len(SHOW), figsize=(3 * len(SHOW), 3.4))
for ax, (ds, c, m, title) in zip(axs, SHOW):
    g = P[(P.dataset == ds) & (P.condition == c) & (P.model == m)]
    info = mne.create_info(list(g.channel), 160., "eeg"); info.set_montage(mont, match_case=False)
    mne.viz.plot_topomap(g.weight.values / g.weight.max(), info, axes=ax, show=False, cmap="Reds", vlim=(0, 1), contours=0, sensors=True)
    acc = pool.query("dataset == @ds and condition == @c and model == @m").acc.iloc[0]
    top = ", ".join(g.sort_values("weight", ascending=False).channel.head(3))
    ax.set_title(f"{title}: {100 * acc:.0f}%\nnajwiększe: {top}", fontsize=8)
plt.tight_layout(); plt.show()
t = pd.read_csv(SPP / "tests.csv").query("fit == 'pooled' and measure == 'acc' and dataset == 'dreyer2023' and model == 'mean'")
t = t[t.b.str.contains("ICA")]
display(Markdown(f"**Dreyer2023, średnie amplitudy 0,5–45 Hz, bez vs po ICA:** {100 * t.acc_a.iloc[0]:.1f}% → {100 * t.acc_b.iloc[0]:.1f}%, "
                 f"różnica {100 * t['diff'].iloc[0]:.1f} pp (CI {ci_txt(t.ci_lo.iloc[0], t.ci_hi.iloc[0])}), p = {t.p.iloc[0]:.1g}, n = {t.n.iloc[0]}."))
""")
md(r"""
- **Ustawienie „84%”** (PhysioNet, szerokie pasmo, od wskazówki): model opiera się na skrajnych
  kanałach czołowo-bocznych (T9, FT7, F7, T7), dokąd dochodzi poziomy ruch oczu.
- **W paśmie 7–30 Hz** CSP opiera się na C3, C4, CP3, CP4, czyli na korze ruchowej: klasyczny obraz
  wyobrażenia ruchu ręki.
- **Dreyer2023:** szerokopasmowy model na średnich amplitudach ma 70%; po usunięciu składowych ocznych
  przez ICA spada do 60% (−10 pp, 80 osób). **To bezpośredni dowód, że szerokopasmowy dekoder
  korzysta z oka.**
""")

# ---------------------------------------------------------------- 5.7
md(r"""
### 5.7 Pułapki metodyczne, które znaleźliśmy po drodze

**(a) Filtr zero-fazowy przesuwa sygnał w czasie.** Domyślne filtry EEG (MNE i większość pipeline’ów) są
zero-fazowe: symetryczne jądro bierze próbki z przyszłości. Przy 0,5–30 Hz jądro ma 6,6 s, więc sakkada
z 0,3 s po wskazówce pojawia się w danych jeszcze przed nią (szara krzywa w 5.4). Skutki: test „czy
oko zna klasę przed wskazówką” daje fałszywie pozytywny wynik, a wycięcie pierwszych 0,5 s nie usuwa
sakkady z okna. Dla pytań o czas trzeba używać filtra przyczynowego (Widmann i in. 2015).

**(b) Regresja EOG może po cichu zniszczyć sygnał.** Regresja zakłada, że kanał EEG = mózg + współczynnik ×
EOG, ze współczynnikiem znacznie poniżej 1 (EEG jest dalej od oka niż elektroda EOG).
""")
code(r"""
qc = pd.read_csv(RES / "eog_regression_qc" / "coefficients.csv")
col, dcol = "coef_abs_max", "dataset"
fig, ax = plt.subplots(figsize=(8, 2.8))
for i, (ds, g) in enumerate(qc.groupby(dcol)):
    ax.scatter(g[col], i + rng.uniform(-.15, .15, len(g)), s=14, color=COL.get(ds, GREY), alpha=.7)
    ax.text(400, i, f"{(g[col] > 1).sum()} z {len(g)} rekordów > 1", va="center", fontsize=8.5)
ax.axvline(1, color=INK, lw=1, ls="--"); ax.set_xscale("log"); ax.set_xlim(right=5000)
ax.set_yticks(range(qc[dcol].nunique()), [DS.get(d, d) for d in sorted(qc[dcol].unique())])
ax.set_xlabel("największy |współczynnik regresji EOG → EEG| w rekordzie (skala log)"); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
""")
md(r"""
W 2a/2b współczynniki są fizjologiczne (do 0,5). W Dreyer2023 w 159 ze 160 rekordów przekraczają 1:
EEG i EOG mają wspólne szerokopasmowe artefakty, a regresja usuwa je razem z sygnałem mózgowym
i obniża trafność dekoderów o 3–8 pp. Wygląda to jak „usunięcie oka kosztuje 3–8 pp”, a jest błędem
metody; ICA tego spadku nie daje (5.5). **Przed interpretacją regresji trzeba sprawdzić jej
współczynniki** (`scripts/eog_regression_qc.py`).

**(c) W PhysioNet klasy w kolejnych próbach są naprzemienne.** Kolejność nie jest losowa: strona celu
zmienia się w 75% par kolejnych prób (2a i Dreyer2023: 57%, 2b: 50%). Model, który rozpozna poprzednią
próbę, mógłby „zgadywać przeciwnie” i zawyżać wynik. Sprawdziliśmy: trafność na próbach, w których
klasa się zmieniła, i na tych, w których się powtórzyła.
""")
code(r"""
CA = RES / "class_alternation"
seq = pd.read_csv(CA / "sequence.csv").groupby("dataset").p_same.mean()
sp_ = pd.read_csv(CA / "split_summary.csv")
NAME = {**PIPE, "binned_mean_lda": "śr. ampl. LDA"}
fig, (a0, a1) = plt.subplots(1, 2, figsize=(14, 3.8), gridspec_kw=dict(width_ratios=[1, 2.6]))
order = ["physionet", "bci_iv_2a", "dreyer2023", "bci_iv_2b"]
a0.barh(range(4), [100 * (1 - seq[d]) for d in order], color=[COL[d] for d in order], height=.6)
for i, d in enumerate(order): a0.text(100 * (1 - seq[d]) + 1, i, f"{100 * (1 - seq[d]):.1f}%", va="center", fontsize=9)
a0.axvline(50, color=INK, lw=.8, ls=":"); a0.set_yticks(range(4), [DS[d] for d in order]); a0.invert_yaxis()
a0.set_xlim(0, 90); a0.set_xlabel("kolejna próba ma inną klasę [%]"); a0.grid(axis="y", visible=False)
x = np.arange(len(sp_))
a1.bar(x - .18, 100 * sp_.alternation, .34, color=EEG_C, label="klasa się zmieniła")
a1.bar(x + .18, 100 * sp_.repeat, .34, color=EYE_C, label="klasa się powtórzyła")
a1.set_xticks(x, [f"{NAME[p]}\n{'bipolar3' if s.startswith('bipolar3') else '„84%”'}" for s, p in zip(sp_.setting, sp_.pipeline)], fontsize=8)
a1.axvline(4.5, color=GREY, lw=.8); a1.axhline(50, color=INK, lw=.8, ls=":"); a1.set_ylim(40, 92)
a1.set_ylabel("trafność PhysioNet [%]"); a1.legend(fontsize=8.5, loc="upper left"); a1.grid(axis="x", visible=False)
plt.tight_layout(); plt.show()
""")
md(r"""
- **Dekodery MI (bipolar3, lewa część wykresu) mają obie trafności równe:** naprzemienność ich nie
  zawyża (różnica < 1 pp, wszystkie CI obejmują 0).
- **Modele „84%” (prawa część) trafiają wyraźnie lepiej, gdy klasa się powtarza:** EEGNet 88,6% wobec
  81,1%. Powód: wzrok zostaje po stronie poprzedniego celu i na początku kolejnej próby myli model,
  gdy cel zmienia stronę. **To kolejny niezależny dowód, że model „84%” czyta położenie oczu.**
- EEG przed wskazówką rozpoznaje klasę poprzedniej próby (PhysioNet 54%, 2a 58%), co w PhysioNet
  w całości tłumaczy „dekodowanie” przed wskazówką (52%).
""")

# ---------------------------------------------------------------- 5.8
md(r"""
### 5.8 Czy wyniki są odporne

**(a) Kontrola zerowa:** te same protokoły z losowo pomieszanymi etykietami treningowymi. Jeśli ewaluacja
gdzieś przepuszcza informację z testu, trafność wyjdzie powyżej poziomu losowego.
""")
code(r"""
nc = pd.read_csv(R / "null_control" / "null_control.csv")
nc["lab"] = nc.run.str.replace("null_", "") + " · " + nc.pipeline.map(lambda p: PIPE.get(p, p)) + " · " + nc.dataset.map(DS)
nc = nc.sort_values(["dataset", "run", "pipeline"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 4.8))
for i, r in nc.iterrows():
    ax.errorbar(r.excess * 100, i, xerr=[[(r.excess - r.excess_ci_lo) * 100], [(r.excess_ci_hi - r.excess) * 100]], fmt="o", color=COL[r.dataset], ms=5, lw=1.5)
ax.axvline(0, color=INK, lw=1, ls="--"); ax.set_yticks(range(len(nc)), nc.lab, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("trafność z pomieszanymi etykietami minus poziom losowy [pp], 95% CI"); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
print(f"komórek: {len(nc)}, wskazujących wyciek: {int(nc.leak.sum())}")
""")
md(r"""
Wszystkie komórki mieszczą się między −3,6 a +3,0 pp. Dwie komórki CSP+LDA w 2b (LOSO i pooled) leżą
nominalnie nad zerem, ale pojedyncze permutacje dają tam od −4 do +7 pp (dodatnie w 4 z 5 ziaren),
czyli to rozrzut permutacji, nie stały wyciek. Kryterium doprecyzowaliśmy po runie
(poziom losowy = częstsza klasa w teście, Holm, efekt we wszystkich 5 ziarnach), jawnie i z oboma
wariantami w `null_control.csv`; pod nim żadna komórka nie wskazuje wycieku.

**(b) Losowanie foldów.** N-LNSO losuje przydział osób do foldów jednym ziarnem. Powtórzyliśmy PhysioNet
z 10 różnymi przydziałami:
""")
code(r"""
SS = RES / "split_sensitivity"
grp = pd.read_csv(SS / "group.csv"); spr = pd.read_csv(SS / "spread.csv"); pss = pd.read_csv(SS / "per_subject.csv")
LAB = {"main 0.5-4 s": "bipolar3 0,5–4 s", "main 0-4 s": "bipolar3 0–4 s", "wide": "„84%”",
       "h4 left_right": "F7−F8 lewa/prawa", "h4 hands_feet": "F7−F8 ręce/stopy"}
fig, ax = plt.subplots(figsize=(12, 3.6))
for i, r in enumerate(spr.itertuples()):
    g = grp[(grp.setting == r.setting) & (grp.pipeline == r.pipeline)]
    ax.scatter(np.full(len(g), i) + np.linspace(-.15, .15, len(g)), 100 * g.acc, s=14, color=COL["physionet"], zorder=3)
    lo, hi = mean_ci(pss[(pss.setting == r.setting) & (pss.pipeline == r.pipeline) & (pss.split_seed == 0)].acc.values)
    ax.plot([i + .3, i + .3], [100 * lo, 100 * hi], color=INK, lw=1.5)
ax.set_xticks(range(len(spr)), [f"{LAB[s]}\n{NAME.get(p, p)}" for s, p in zip(spr.setting, spr.pipeline)], fontsize=8)
ax.axhline(50, color=INK, lw=.8, ls=":"); ax.set_ylabel("średnia trafność [%]"); ax.grid(axis="x", visible=False)
plt.tight_layout(); plt.show()
tt = pd.read_csv(SS / "tests.csv")
print("H4 przy 10 przydziałach: efekt", f"{100 * tt[tt.hypothesis == 'H4'].effect.min():.1f}–{100 * tt[tt.hypothesis == 'H4'].effect.max():.1f} pp,",
      f"p ≤ {tt[tt.hypothesis == 'H4'].p.max():.1g};  H3: p = {tt[tt.hypothesis == 'H3'].p.min():.2f}–{tt[tt.hypothesis == 'H3'].p.max():.2f}")
""")
md(r"""
Kropki: średnia przy każdym z 10 przydziałów; czarna kreska: 95% CI po osobach (dla skali). Średnie
przesuwają się o 0,65–1,42 pp, mniej niż połowa przedziału ufności; H4 jest istotna, a H3 nieistotna
przy każdym przydziale.

**(c) Które decyzje w pipeline zmieniają wynik.** Każdy punkt: zmiana trafności (wariant minus
ustawienie bazowe, te same osoby) dla jednego modelu, zbioru i protokołu.
""")
code(r"""
import re
from src.eval.stats import holm
DECISION = {("none", "zscore"): "brak normalizacji (zamiast z-score)", ("ea", "zscore"): "EA zamiast z-score",
            ("zscore_calib", "zscore"): "normalizacja z 20 pierwszych prób",
            ("reg", "none"): "regresja EOG, 7–30 Hz", ("wbreg", "wbnone"): "regresja EOG, 0,5–30 Hz",
            ("wbnone", "none"): "pasmo 0,5–30 zamiast 7–30 Hz", ("w0", "w05"): "okno 0–4 s zamiast 0,5–4 s",
            ("none", "koellod"): "bez wykluczeń osób", ("extended", "koellod"): "rozszerzone wykluczenia osób"}
rows = []
for f in sorted(R.glob("compare_*/paired.csv")):
    name = f.parent.name[len("compare_"):]
    model = next((m for m in sorted(PIPE, key=len, reverse=True) if name.endswith("_" + m)), None)
    if model is None: continue
    for r in pd.read_csv(f).itertuples():
        dec = DECISION.get((r.condition.split(":")[0], r.versus.split(":")[0]))
        if dec: rows.append(dict(decyzja=dec, dataset=r.dataset, model=model, src=name, d=100 * r.mean_diff, p_holm=r.p_holm))
EFF = pd.DataFrame(rows).drop_duplicates(["decyzja", "dataset", "model", "src"])
order = EFF.groupby("decyzja").d.agg(lambda x: x.abs().max()).sort_values().index
fig, ax = plt.subplots(figsize=(11, .45 * len(order) + 1.2))
for i, dec in enumerate(order):
    e = EFF[EFF.decyzja == dec]
    ax.plot([e.d.min(), e.d.max()], [i, i], color="#dfe3e8", lw=6, solid_capstyle="round", zorder=1)
    for ds, g in e.groupby("dataset"):
        sig = (g.p_holm < 0.05).to_numpy(); yy = i + rng.uniform(-.17, .17, len(g))
        ax.scatter(g.d[sig], yy[sig], s=24, color=COL[ds], zorder=3, edgecolor="white", lw=.5)
        ax.scatter(g.d[~sig], yy[~sig], s=24, facecolor="white", edgecolor=COL[ds], lw=1.1, zorder=2)
ax.axvline(0, color=INK, lw=.8); ax.set_yticks(range(len(order)), order); ax.grid(axis="y", visible=False)
for ds in ("physionet", "bci_iv_2a", "bci_iv_2b"): ax.scatter([], [], color=COL[ds], s=24, label=DS[ds])
ax.scatter([], [], facecolor="white", edgecolor=GREY, s=24, label="nieistotne po Holmie")
ax.legend(loc="lower center", ncol=4, bbox_to_anchor=(.5, 1.0), fontsize=8.5)
ax.set_xlabel("zmiana trafności [pp]"); plt.tight_layout(); plt.show()
""")
md(r"""
- **Normalizacja ma największy wpływ, ale tylko gdy jej brak** (EEGNet do −24 pp). Z-score i EA są
  wymienne.
- **Pasmo 0,5–30 zamiast 7–30 Hz** i regresja EOG w szerokim paśmie zmieniają wynik o kilka pp (tam
  jest sygnał oka); w 7–30 Hz regresja nie zmienia nic.
- **Okno i wykluczenia osób** zmieniają wynik o ±2 pp lub mniej. Strojenie hiperparametrów (osobny run,
  `notebooks/motor_imagery.ipynb` 3.10d) nie poprawiło żadnego modelu istotnie.
""")

# ---------------------------------------------------------------- 6
md(r"""
## 6. Wnioski, ograniczenia, co dalej

**Wnioski**
1. **Sygnał oczu jest realnym, silnym źródłem informacji o klasie w paradygmatach MI**, najsilniejszym,
   gdy bodziec jest z boku ekranu, ale obecnym także przy strzałce na środku (oczy podążają za
   kierunkiem strzałki ok. 0,25 s po niej).
2. **To, czy dekoder z niego korzysta, zależy od pasma i kanałów.** Dekodery na kanałach ruchowych w
   7–30 Hz praktycznie nie (usunięcie oka: < 1,5 pp), dekodery szerokopasmowe na wszystkich kanałach
   tak (ustawienie „84%”, −10 pp po ICA w Dreyer2023).
3. **Wysoki wynik MI-EEG między osobami należy sprawdzić pod kątem oczu**, zanim zostanie zgłoszony:
   kontrola kierunku bodźca, klasyfikator na samym EOG/F7−F8 z filtrem przyczynowym, wzorce aktywacji
   i trafność po ICA. Uczciwy poziom dla PhysioNet między osobami to ok. 63–65%, nie 84%.
4. **Trzy pułapki metodyczne** (filtr zero-fazowy, regresja EOG bez kontroli współczynników,
   nielosowa kolejność prób) mogą zarówno ukryć, jak i fałszywie pokazać udział oczu.

**Ograniczenia**
- PhysioNet i Stieger2021 nie mają kanałów EOG: tam opieramy się na F7 − F8 i kontrolach; bezpośrednie
  dowody pochodzą z 2a, 2b i Dreyer2023.
- 2a i 2b mają po 9 osób: ich wyniki zerowe to słaby dowód braku efektu.
- Część analiz to analizy post hoc (po obejrzeniu wyników testów konfirmacyjnych); są oznaczone i nie
  wchodzą do rodziny Holma.
- Nie mamy kanałów EMG, więc udziału mięśni (np. w paśmie gamma) nie rozstrzygamy.

**Co dalej** (`docs/paper/TODO.md`)
- tekst pracy: outline, wyniki, dyskusja, literatura weryfikowana w Crossref;
- własny eksperyment: wskazówka na środku, fiksacja wzroku, nagrywane EOG;
- poza tą pracą: nowoczesne i pretrenowane modele (czy też uczą się oka), scenariusz online, kolejne sesje
  Stieger2021 (czy z treningiem rośnie udział oka).
""")

# ---------------------------------------------------------------- 7
md(r"""
## 7. Jak to odtworzyć i gdzie co leży

```bash
make paper-env                                            # środowisko (wersje z requirements-paper.txt)
make paper-fetch MNE_DATA=~/data/mne DATA_DIR=~/data/eegmmidb
make paper       MNE_DATA=~/data/mne DATA_DIR=~/data/eegmmidb   # główna macierz, tag paper-frozen-v2 -> results/paper
make post-hoc    MNE_DATA=~/data/mne DATA_DIR=~/data/eegmmidb   # wszystkie analizy po runie + notebooki, tag paper-frozen-v3
python scripts/notebooks/build_final_report.py notebooks/final_report.ipynb   # ten notebook
```

| co | gdzie |
|---|---|
| hipotezy, plany i wyniki każdej analizy (po polsku) | `docs/paper/HYPOTHESES.md` |
| metody | `docs/paper/METHODS.md` |
| szczegółowy notebook: dane, pipeline krok po kroku, wszystkie analizy | `notebooks/motor_imagery.ipynb` |
| główny run (H1–H4, ablacje, kontrola zerowa); wszystkie tabele w jednej bazie | `results/paper/`, `results/paper/all_results.sqlite` |
| Dreyer2023, filtr przyczynowy, ICA, kontrola regresji | `results/dreyer2023`, `results/h1_causal`, `results/h3_causal`, `results/ica_eog`, `results/eog_regression_qc` |
| wzorce przestrzenne, EEG w czasie i pasmach | `results/spatial_patterns`, `results/eeg_time_band` |
| Stieger2021, naprzemienność klas, losowanie foldów | `results/stieger2021`, `results/class_alternation`, `results/split_sensitivity` |
| pierwotne 84% i runy eksploracyjne | `results/final`, `docs/results.md`, `docs/lab_notebook.md` |

`results/` nie jest w git (GB danych); kopia z kodem i configami: archiwum zip w `~/backups/`.
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"display_name": "motor-imagery (.venv)", "language": "python", "name": "motor-imagery"}
nbf.write(nb, sys.argv[1] if len(sys.argv) > 1 else "notebooks/final_report.ipynb")
