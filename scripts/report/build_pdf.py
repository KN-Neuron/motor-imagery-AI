# ruff: noqa: E501  (report prose and figure captions in long Polish strings)
"""Assemble the status report PDF from $REPORT_DIR/{fig,tab} (scripts/report/make_report.sh).

Needs reportlab, pandas and pyyaml (any Python; reportlab is not a dependency of the project code). Polish
text, DejaVu fonts (taken from matplotlib). Usage: python build_pdf.py [output.pdf]
"""

import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import yaml
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.tableofcontents import TableOfContents

REPO = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("REPORT_DIR", REPO / "results/report")).resolve()
FIG, TAB = W / "fig", W / "tab"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else W / f"raport_stanu_{date.today().isoformat()}.pdf"
FONTS = Path(
    os.environ.get("REPORT_FONTS")
    or next(
        (
            p
            for p in sorted(
                REPO.glob(".venv/lib/python*/site-packages/matplotlib/mpl-data/fonts/ttf")
            )
        ),
        "",
    )
)
if not (FONTS / "DejaVuSans.ttf").exists():
    sys.exit("DejaVu fonts not found: set REPORT_FONTS to a directory with DejaVuSans*.ttf")
for name, f in (
    ("DV", "DejaVuSans.ttf"),
    ("DVB", "DejaVuSans-Bold.ttf"),
    ("DVI", "DejaVuSans-Oblique.ttf"),
    ("DVM", "DejaVuSansMono.ttf"),
):
    pdfmetrics.registerFont(TTFont(name, str(FONTS / f)))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DVI", boldItalic="DVB")

ss = getSampleStyleSheet()
BODY = ParagraphStyle(
    "body", parent=ss["Normal"], fontName="DV", fontSize=9, leading=12.5, spaceAfter=4
)
SMALL = ParagraphStyle(
    "small", parent=BODY, fontSize=7.5, leading=9.5, textColor=colors.HexColor("#444444")
)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.2, leading=8.8, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="DVB")
H1 = ParagraphStyle(
    "h1",
    parent=BODY,
    fontName="DVB",
    fontSize=15,
    leading=19,
    spaceBefore=6,
    spaceAfter=8,
    textColor=colors.HexColor("#1f3b63"),
)
H2 = ParagraphStyle(
    "h2",
    parent=BODY,
    fontName="DVB",
    fontSize=11,
    leading=14,
    spaceBefore=8,
    spaceAfter=4,
    textColor=colors.HexColor("#1f3b63"),
)
TITLE = ParagraphStyle("title", parent=H1, fontSize=20, leading=25, alignment=TA_CENTER)
BOX = ParagraphStyle(
    "box",
    parent=BODY,
    backColor=colors.HexColor("#eef3fa"),
    borderPadding=6,
    borderColor=colors.HexColor("#9fb6d6"),
    borderWidth=0.5,
    spaceBefore=6,
    spaceAfter=10,
)
WARN = ParagraphStyle(
    "warn", parent=BOX, backColor=colors.HexColor("#fdf1e6"), borderColor=colors.HexColor("#e0a060")
)
CODE = ParagraphStyle(
    "code",
    parent=BODY,
    fontName="DVM",
    fontSize=7,
    leading=9,
    backColor=colors.HexColor("#f4f4f4"),
    borderPadding=4,
    spaceBefore=2,
    spaceAfter=6,
)


class Doc(SimpleDocTemplate):
    def afterFlowable(self, f):
        if isinstance(f, Paragraph) and f.style.name in ("h1", "h2"):
            level = 0 if f.style.name == "h1" else 1
            key = f"h{id(f)}"
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (level, f.getPlainText(), self.page, key))
            self.canv.addOutlineEntry(f.getPlainText(), key, level=level, closed=level > 0)


story = []
P = lambda t, st=BODY: story.append(Paragraph(t, st))  # noqa: E731


def h1(t):
    story.append(PageBreak())
    P(t, H1)


def bullets(items, st=BODY):
    for it in items:
        story.append(Paragraph(it, st, bulletText="•"))


def fig(name, width=17.0, caption=None):
    f = FIG / f"{name}.png"
    if not f.exists():
        P(f"<i>(brak wykresu {name})</i>", SMALL)
        return
    from reportlab.lib.utils import ImageReader

    iw, ih = ImageReader(str(f)).getSize()
    w = width * cm
    img = Image(str(f), width=w, height=w * ih / iw)
    parts = [img]
    if caption:
        parts.append(Paragraph(caption, SMALL))
    story.append(KeepTogether(parts + [Spacer(1, 6)]))


def table(rows, header=None, widths=None, fs=None, zebra=True):
    data = []
    if header:
        data.append([Paragraph(str(h), CELLB) for h in header])
    for r in rows:
        data.append([c if not isinstance(c, str) else Paragraph(c, CELL) for c in r])
    t = Table(
        data, colWidths=[w * cm for w in widths] if widths else None, repeatRows=1 if header else 0
    )
    st = [
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#bbbbbb")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
    ]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dfe7f2")))
    if zebra:
        for i in range(1 if header else 0, len(data)):
            if i % 2 == 0:
                st.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#f7f9fc")))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 6))


pct = lambda v: f"{100 * v:.1f}".replace(".", ",")  # noqa: E731
num = lambda v, d=3: f"{v:.{d}f}".replace(".", ",")  # noqa: E731


def pval(p):
    return f"{p:.2g}".replace(".", ",") if p >= 0.001 else "< 0,001"


info = json.loads((TAB / "info.json").read_text())
commit = subprocess.run(
    ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True
).stdout.strip()
n_tests = int(os.environ.get("REPORT_N_TESTS", "0")) or "?"

# =================================================================== title + summary
story.append(Spacer(1, 3 * cm))
P("Motor imagery: PhysioNet EEGMMIDB, BCI Competition IV 2a i 2b", TITLE)
P(
    "Stan kodu, zaimplementowane metody, wyniki wstępne i plan runów na serwer",
    ParagraphStyle("sub", parent=BODY, fontSize=12, leading=16, alignment=TA_CENTER),
)
story.append(Spacer(1, 1 * cm))
P(
    f"KN Neuron, Politechnika Wrocławska. Raport wygenerowany {date.today().strftime('%d.%m.%Y')}, gałąź "
    f"<font name='DVM'>paper-prep</font>, commit <font name='DVM'>{commit}</font>.",
    ParagraphStyle("c", parent=BODY, alignment=TA_CENTER),
)
story.append(Spacer(1, 1.2 * cm))
P(
    "<b>W skrócie</b><br/>"
    "1. Kod pod paper jest gotowy: jeden loader dla trzech zbiorów, pięć protokołów ewaluacji (cross-subject "
    "N-LNSO i LOSO, transfer między zbiorami, pooled stratyfikowany, within-subject między sesjami), kontrola "
    "wycieku ocznego (klasyfikator na samym EOG), ablacje EOG, pasma i normalizacji, klasyfikacja binarna i pełna, "
    "statystyka na poziomie osoby, ITR i koszt pisania w spellerze BrainBoard. "
    f"Testy: {n_tests} przechodzi (dane syntetyczne), lint bez nowych błędów.<br/>"
    "2. Na prawdziwych danych mamy: dawne wyniki PhysioNet (84% najpewniej głównie z oka, dowody pośrednie; uczciwe MI około 66,6%), "
    "wyniki cross-subject CSP+LDA i TS+LR na trzech zbiorach, EEGNet z regresją EOG i bez na 2a/2b oraz "
    "nowy podgląd metod klasycznych (sesje, EOG-only, normalizacja, 4 klasy), policzony do tego raportu.<br/>"
    "3. Na serwer czeka macierz 38 runów <font name='DVM'>run_unified</font> + kontrola EOG + porównania i koszt "
    "pisania, seedy 0-4. Szacunek: około 330 godzin CPU (Mac) dla sieci; potrzebny GPU, a fazę ablacji "
    "normalizacji warto odchudzić.<br/>"
    "4. Główne ryzyko statystyczne: 9 osób w 2a i 2b. Różnice poniżej około 3 pp są tam praktycznie "
    "niewykrywalne; PhysioNet (105 osób) niesie moc.",
    BOX,
)
P(
    "Ten raport opisuje stan na dziś. Liczby oznaczone jako <b>podgląd</b> pochodzą z jednego seeda, tylko z metod "
    "klasycznych i z lokalnego CPU: nie są wynikami papera.",
    WARN,
)

story.append(PageBreak())
P("Spis treści", ParagraphStyle("tochead", parent=H1))
toc = TableOfContents()
toc.levelStyles = [
    ParagraphStyle("t0", parent=BODY, fontName="DVB", fontSize=9.5, leftIndent=0, leading=13),
    ParagraphStyle("t1", parent=BODY, fontSize=8.5, leftIndent=14, leading=11),
]
story.append(toc)

# =================================================================== 1. context
h1("1. Kontekst: BrainBoard i dlaczego klasyfikacja binarna")
P(
    "Projekt powstał jako część BrainBoard (KN Neuron): klawiatury sterowanej EEG. Klawiatura ma trzy polecenia: "
    "wyobrażenie ruchu lewej ręki przesuwa kursor w lewo, prawej w prawo, a świadome mrugnięcie zatwierdza wybór. "
    "Zatwierdzenie idzie przez EOG (detektor mrugnięć na Fp1/Fp2 albo osobny kanał BioAmp EXG), więc od motor "
    "imagery potrzebne są tylko dwie klasy. Mniej klas oznacza wyższą trafność pojedynczej decyzji przy "
    "kilkunastu kanałach suchego czepka (BrainAccess MIDI, 16 kanałów). Układy klawiatury: Hex-O-Spell (6 sektorów "
    "po 6 liter), Ring-O-Spell z bigramami polskimi i drzewo Huffmana; na gałęzi WD-simulation algorytm genetyczny "
    "optymalizuje rozmieszczenie liter na tekście."
)
P(
    "Wątek wspólny z paperem: w PhysioNet wskazówka pojawia się z lewej lub prawej strony ekranu, a w klawiaturze "
    "użytkownik patrzy na sektor po lewej lub prawej. W obu przypadkach kierunek wzroku koreluje z intencją, a "
    "mrugnięcie jest celowym sygnałem sterującym. Kontrola wycieku ocznego jest więc warunkiem uczciwego sterowania, "
    "a nie tylko porządkiem w ewaluacji."
)
P("1.1 Skąd się wzięło 84% i co z niego zostało (PhysioNet, N = 106)", H2)
P(
    "Pierwotny pipeline (<font name='DVM'>train.py</font>, podział po osobach 60/20/10/10) dawał 84,3% na holdoucie. "
    "Pod ścisłym protokołem N-LNSO wynik się powtarza (83,5%), ale dowody pośrednie wskazują, że w większości "
    "pochodzi z sygnału oka: same kanały F7 i F8 poniżej 4 Hz dają 81,3%. Zbiór nie ma kanałów EOG, a F7 i F8 "
    "rejestrują też czołowe EEG i wolne potencjały korowe, więc to najbardziej prawdopodobne wyjaśnienie, nie "
    "dowód. Kontrola naturalna (te same osoby, cel u góry lub u dołu ekranu w runach 6, 10, 14) jest "
    "przygotowana, jeszcze nie policzona. Po regresji kanałów czołowych, w paśmie 7-30 Hz i oknie 0,5-4 s zostaje "
    "66,6%. Replikacja opublikowanego CNN-GRU spada przy podziale po osobach do poziomu losowego."
)
fig(
    "legacy_eye",
    16,
    "Rys. 1. Dawne wyniki PhysioNet (docs/results.md, sekcje 1, 2, 5). Czerwone: konfiguracje "
    "z dostępem do sygnału oka; niebieskie: motor imagery po usunięciu oka.",
)
P("1.2 Okno czasowe: dlaczego zaczynamy 0,5 s po wskazówce", H2)
P(
    "Wycięcie pierwszych 0,5 s po pojawieniu się wskazówki obniża wynik bardzo różnie zależnie od ustawienia: "
    "o 17 pp na 64 kanałach w paśmie 7-30 Hz, o 5 pp w paśmie 0,5-45 Hz i tylko o 2 pp na kanałach ruchowych po "
    "regresji sygnału oka (docs/lab_notebook.md, sekcje 3.4, 3.5, 3.7)."
)
fig(
    "legacy_window",
    15,
    "Rys. 2. Okno 0-4 s vs 0,5-4 s po wskazówce, EEGNet, PhysioNet. Liczby: spadek po "
    "usunięciu pierwszych 0,5 s.",
)
P(
    "<b>Interpretacja.</b> W EEGMMIDB cel pojawia się z lewej albo prawej strony ekranu i jest widoczny w trakcie "
    "zadania (opis zbioru na PhysioNet). Pierwsze pół sekundy niesie więc odpowiedź wzrokową na boczny bodziec (zlateralizowany "
    "potencjał wywołany nad półkulą przeciwną) i sakkadę w stronę celu. Oba sygnały są zsynchronizowane ze "
    "wskazówką i zależne od strony, czyli od klasy, a nie są wyobrażeniem ruchu. W paśmie 7-30 Hz to główne źródło "
    "przewagi okna 0-4 s (-17 pp po wycięciu). W szerokim paśmie utrzymane spojrzenie w bok zostaje w sygnale przez "
    "całą próbę jako wolna zmiana potencjału, więc wycięcie początku kosztuje mniej (-5 pp). Po usunięciu sygnału oka "
    "i ograniczeniu do kanałów ruchowych różnica spada do 2 pp, czyli tyle, ile można przypisać wczesnej fazie "
    "samego zadania. Desynchronizacja mu/beta przy wyobrażeniu ruchu narasta dopiero w kolejnych setkach "
    "milisekund, więc okno od 0,5 s zachowuje sygnał, o który chodzi.",
    BOX,
)
P(
    "Ograniczenie: PhysioNet nie ma kanałów EOG, więc nie da się tu rozdzielić odpowiedzi wzrokowej od sakkady. "
    "Dlatego okno 0,5-4,0 s jest domyślne we wszystkich configach unified (tmin = 0,5). Test hipotezy na nowych "
    "danych: w 2a/2b wskazówka jest wyświetlana na środku ekranu (według opisu zbiorów, do weryfikacji w źródłach "
    "pierwotnych), więc jeśli spadek po wycięciu 0-0,5 s wynika z bocznego bodźca, w 2a/2b powinien być znacznie "
    "mniejszy niż w PhysioNet. To jedna para configów (tmin 0 vs 0,5) w macierzy; na razie jej tam nie ma.",
    WARN,
)
fig(
    "legacy_mi_mm",
    9.5,
    "Rys. 3. Wyobrażenie vs wykonanie ruchu po regresji oka (docs/results.md, sekcja 3). "
    "Metody kowariancyjne zyskują na wykonaniu, EEGNet nie.",
)
lg = info.get("legacy") or {
    "mi_eegnet_n": 0,
    "mi_eegnet_mean": float("nan"),
    "mi_eegnet_frac_sig": float("nan"),
}
fig(
    "legacy_mi_hist",
    9.5,
    f"Rys. 4. Rozkład dokładności per osoba, EEGNet MI po regresji oka (results/local/mi_eegnet, "
    f"N = {lg['mi_eegnet_n']}, średnia {pct(lg['mi_eegnet_mean'])}%). Indywidualnie istotnych (binomial, p < 0,05): "
    f"{pct(lg['mi_eegnet_frac_sig'])}% osób.",
)

# =================================================================== 2. data
h1("2. Dane")
P(
    "Trzy publiczne zbiory, jeden loader (<font name='DVM'>src/datasets</font>). Pliki BNCI (2a, 2b) są na licencji "
    "CC BY-ND 4.0, PhysioNet EEGMMIDB na ODC-By 1.0: żadne z nich nie trafiają do repozytorium."
)
table(
    [
        [
            "PhysioNet EEGMMIDB",
            "109 (105 po wykluczeniach)",
            "64, 160 Hz",
            "brak EOG",
            "1 (runy 4/8/12 i 6/10/14)",
            "L/P pięść; obie pięści / stopy",
            "doi:10.13026/C28G6P; Schalk i in. 2004 (IEEE TBME 51(6):1034)",
        ],
        [
            "BCI IV 2a",
            "9",
            "22 EEG + 3 EOG, 250 Hz",
            "3 kanały + blok kalibracji",
            "T (trening), E (ewaluacja)",
            "L, P, stopy, język",
            "Tangermann i in. 2012, doi:10.3389/fnins.2012.00055",
        ],
        [
            "BCI IV 2b",
            "9",
            "C3, Cz, C4 bipolarnie + 3 EOG, 250 Hz",
            "3 kanały, bez kalibracji",
            "1-5",
            "L, P",
            "jw.",
        ],
    ],
    ["zbiór", "osoby", "kanały", "EOG", "sesje", "klasy", "źródło"],
    [2.4, 2.1, 2.4, 2.2, 2.4, 2.4, 3.6],
)
d = (
    pd.read_csv(TAB / "datasets.csv")
    if (TAB / "datasets.csv").stat().st_size > 2
    else pd.DataFrame(
        columns=[
            "zbior",
            "osoby",
            "proby",
            "proby_na_osobe_mediana",
            "min",
            "max",
            "sesje",
            "lewa",
            "prawa",
            "ksztalt",
        ]
    )
)
P(
    "Zbiory po loaderze (cache epok, montaż bipolar3, 7-30 Hz, okno 0,5-4 s po wskazówce, 160 Hz, klasy L/P):",
    BODY,
)
table(
    [
        [
            r.zbior,
            str(r.osoby),
            str(r.proby),
            f"{r.proby_na_osobe_mediana} ({r.min}-{r.max})",
            r.sesje,
            f"{r.lewa} / {r.prawa}",
            r.ksztalt,
        ]
        for r in d.itertuples()
    ],
    [
        "zbiór",
        "osoby",
        "próby",
        "próby na osobę: mediana (min-max)",
        "sesje",
        "lewa / prawa",
        "kanały x próbki",
    ],
    [2.4, 1.3, 1.5, 3.8, 2.4, 2.4, 2.6],
)
fig(
    "data_trials",
    17,
    "Rys. 5. Liczba prób L/P na osobę i sesję. 2b ma 18 z 123 osób, ale około 40-49% "
    "prób treningowych w trybie pooled; stąd opcja limitu prób na osobę i stratyfikacja foldów.",
)
P(
    "Etykiety PhysioNet zależą od runu. Strona zbioru: T1/T2 znaczą lewa/prawa pięść w runach jednostronnych "
    "i obie pięści/obie stopy w runach ręce-stopy; tabela runów w dokumentacji <font name='DVM'>mne.datasets.eegbci</font>: "
    "runy 4, 8, 12 to wyobrażenie lewa/prawa, 6, 10, 14 to wyobrażenie ręce/stopy (3, 7, 11 i 5, 9, 13 to wykonanie). "
    "Adapter nazywa T1/T2 według runu. Wykluczenia osób: lista koellod2023 (88, 89, 92, 100)."
)

# =================================================================== 3. pipeline
h1("3. Jak działa loader (src/datasets)")
P(
    "Jedna ścieżka od adaptera do tablicy prób. Nic po <font name='DVM'>load_dataset</font> nie rozgałęzia się "
    "na nazwie zbioru; różnice obsługują tylko adapter oraz moduły montażu i EOG."
)
P(
    "Kolejność kroków (identyczna dla każdego zbioru):<br/>"
    "<font name='DVM'>adapter (RawRecord: surowy sygnał, adnotacje = wskazówka) -> referencja -> usunięcie EOG "
    "(na sygnale ciągłym) -> wybór kanałów / montaż -> filtr pasmowy -> resampling (antyaliasing) -> epoki "
    "względem wskazówki -> wybór klas -> normalizacja per (osoba, sesja), bez etykiet</font>",
    CODE,
)
cfg_rows = [
    (
        "montage",
        "bipolar3",
        "bipolar3 (C3, Cz, C4 bipolarnie, wspólny dla 3 zbiorów), common22 (22 kanały 2a, "
        "PhysioNet + 2a), all (tylko PhysioNet)",
    ),
    ("reference", "native", "native albo car (średnia wspólna)"),
    (
        "eog",
        "highpass",
        "regression_eog (regresja na 3 kanałach EOG; 2a z bloku kalibracji), regression_proxy "
        "(PhysioNet: regresja na kanałach czołowych), highpass (filtr 1 Hz), none",
    ),
    (
        "eog_fit",
        "session",
        "calibration (2a) albo session; brak kalibracji -> fallback z wpisem w logu",
    ),
    ("band", "7-30 Hz", "filtr FIR zero-phase; causal=True: minimum phase"),
    ("sfreq", "160 Hz", "wspólna częstotliwość; zdarzenia przeliczane w sekundach"),
    ("tmin, tmax", "0,5-4,0 s", "okno po wskazówce (prawostronnie otwarte)"),
    (
        "classes",
        "left_hand, right_hand",
        "lista klas; y = pozycja na liście; inne klasy odrzucane; brak klasy w zbiorze = błąd",
    ),
    (
        "normalization",
        "zscore_subject_channel",
        "none, zscore_subject_channel, euclidean_alignment",
    ),
    (
        "norm_fit",
        "all",
        "all (cała sesja, transduktywnie) albo first_n (pierwsze norm_calib_trials = 20 prób)",
    ),
    ("reject_artifacts", "false", "odrzucanie prób oznaczonych w plikach .mat (2a/2b)"),
    ("physionet_runs", "R04, R08, R12", "dla 4 klas: R04, R06, R08, R10, R12, R14"),
    ("subjects", "wszystkie", "podzbiór osób (np. tryb próbny)"),
]
table(
    [[a, b, c] for a, b, c in cfg_rows],
    ["klucz DatasetConfig", "domyślnie", "znaczenie / wartości"],
    [3.2, 3.4, 10.4],
)
P("3.1 Weryfikacja sygnału na prawdziwych danych", H2)
lat = pd.read_csv(TAB / "lateralisation.csv")
P(
    "Desynchronizacja związana ze zdarzeniem (ERD) przy wyobrażeniu ruchu jednej ręki obniża moc mu/beta nad "
    "półkulą przeciwną. Miara: log var(C4) - log var(C3) w paśmie 7-30 Hz, średnio per osoba, osobno dla wskazówki "
    "lewej i prawej; oczekiwany znak różnicy lewa - prawa: ujemny."
)
table(
    [
        [
            r.zbior,
            str(r.osoby),
            num(r.srednia_roznica),
            f"{r.ujemnych}/{r.osoby}",
            pval(r.p_wilcoxon),
        ]
        for r in lat.itertuples()
    ],
    [
        "zbiór",
        "osoby",
        "średnia różnica lewa - prawa",
        "osoby ze znakiem ujemnym",
        "p (Wilcoxon, dwustronny)",
    ],
    [3, 1.6, 4, 4, 4],
)
fig(
    "data_lateralisation",
    17,
    "Rys. 6. Lateralizacja ERD per osoba. Punkt pod przekątną: zgodnie z fizjologią.",
)
P(
    "Wcześniejsze kontrole loadera (docs/datasets.md): kształty i jednostki zgodne we wszystkich zbiorach; brak "
    "kanałów EOG w X (test + kontrola w czasie działania); korelacja EEG-EOG po regresji na danych niewidzianych "
    "przy dopasowaniu: 2a 0,383 -> 0,147, 2b 0,431 -> 0,108; within-subject CSP+LDA 2a 76,5% (common22, regresja), "
    "2b 78,5%; klasyfikator na samym EOG: 2a 58,8% (49-79%), 2b 54,5% (46-81%)."
)
eog = pd.read_csv(TAB / "eog_effect.csv")
cu = info.get("cache_used", {})
P("3.2 Ile metoda EOG zmienia sygnał w paśmie 7-30 Hz", H2)
fig(
    "eog_effect",
    12,
    "Rys. 7. Względna zmiana X po metodzie EOG w stosunku do braku usuwania, per osoba "
    "(najnowsze pliki cache).",
)
agg = eog.groupby(["dataset", "method"]).rel.median()
P(
    "Mediany: "
    + "; ".join(f"{a} {b}: {num(v, 2)}%" for (a, b), v in agg.items())
    + ". Pliki cache: "
    + "; ".join(f"{k}: {v[0]} ({v[2]})" for k, v in cu.items() if "physionet" not in k)
    + ".",
    SMALL,
)
P(
    "Wniosek: highpass 1 Hz zmienia X o mniej niż 0,1% przy paśmie 7-30 Hz (wszystkie 18 osób 2a i 2b), więc "
    "ablacja highpass vs none w tym paśmie niczego nie mierzy; regresja EOG zmienia sygnał o 15-21%. Dlatego "
    "ablacja EOG jest w dwóch pasmach, a highpass porównujemy w paśmie 0,5-30 Hz.",
    BOX,
)
P(
    "Ważne przy okazji: pierwsza wersja tego wykresu, zbudowana ze starszych plików cache, pokazywała dla 2a "
    "zmianę 10-20% dla highpass. Pliki none i highpass pochodziły z różnych wersji kodu, bo klucz cache nie "
    "zawierał wtedy wersji kodu preprocessingu. Na plikach zbudowanych obecnym kodem (nowy klucz) różnica znika. "
    "To potwierdza, że dołożenie skrótu kodu do klucza cache było potrzebne, i że wyników z różnych dni nie wolno "
    "porównywać bez sprawdzenia run_meta.json.",
    WARN,
)

# =================================================================== 4. protocols
h1("4. Protokoły ewaluacji")
P(
    "Jednostką niezależną jest osoba. Osoby testowe nigdy nie trafiają do treningu ani do wyboru checkpointu; "
    "test jest używany raz na (pipeline, fold, seed). Seedy uśredniamy per osoba przed jakimkolwiek testem."
)
table(
    [
        [
            "within (N-LNSO)",
            "cross-subject wewnątrz zbioru: foldy po osobach, walidacja z osób treningowych "
            "(Del Pup i in. 2025, arXiv:2505.13021)",
            "--mode within --n-outer 5",
            "PhysioNet",
        ],
        [
            "within, LOSO",
            "jedna osoba testowa na fold; --min-val-subjects 2 zamiast 1 osoby walidacyjnej przy 9 osobach",
            "--n-outer 0 --min-val-subjects 2",
            "2a, 2b",
        ],
        [
            "cross",
            "trening na całym zbiorze A, test na wszystkich osobach zbioru B",
            "--mode cross",
            "PhysioNet -> 2a/2b",
        ],
        [
            "pooled",
            "N-LNSO na połączonych zbiorach; --stratify: każdy fold i walidacja mają osoby z każdego zbioru; "
            "--train-trials-per-subject: limit prób na osobę (zbalansowany klasowo)",
            "--mode pooled --stratify",
            "3 zbiory",
        ],
        [
            "session",
            "within-subject: trening na wcześniejszych sesjach, test na późniejszych (podział konkursowy: "
            "2a T->E, 2b 1-3 -> 4-5). Sieci dostają walidację z sesji treningowych. Tylko te liczby można porównywać "
            "z konkursem",
            "--mode session",
            "2a, 2b",
        ],
    ],
    ["protokół", "co mierzy", "flagi", "zbiory"],
    [2.4, 9.2, 3.6, 1.8],
)
fig(
    "protocols",
    17.5,
    "Rys. 8. Przypisanie osób do foldów: N-LNSO (5 foldów) i LOSO dla 9 osób oraz skład "
    "testu w trybie pooled bez stratyfikacji i z nią (123 osoby).",
)
P(
    "Dodatkowo: <font name='DVM'>--resume</font> wznawia przerwany run od zapisanych części (pipeline x zbiór), "
    "plik częściowy po każdym pipeline, <font name='DVM'>run_meta.json</font> z commitem, wersjami pakietów i "
    "skrótem kodu preprocessingu, klucz cache epok zależny od wersji kodu, <font name='DVM'>--device</font> "
    "(cuda, mps, cpu), <font name='DVM'>--subjects</font> (podzbiór osób)."
)

P("4.1 Modele", H2)
table(
    [
        [
            "csp_lda, csp_lda_k2, csp_lda_k4",
            "CSP (MNE, ledoit-wolf, log) + LDA; 6 / 2 / 4 filtry; wieloklasowo przez "
            "component_order=mutual_info",
            "nie (bez walidacji)",
        ],
        ["ts_lr", "kowariancje OAS, przestrzeń styczna (pyRiemann), regresja logistyczna", "nie"],
        [
            "eegnet, eegnet_maxnorm",
            "EEGNet (własna implementacja), Adam, cosine LR, wybór epoki po val_loss",
            "tak",
        ],
        ["shallow, deep", "braindecode ShallowFBCSPNet / Deep4Net", "tak"],
        ["eegnet_transformer", "przestrzenny EEGNet-Transformer", "tak"],
        ["heog_lda", "kontrola: F7-F8 w 8 przedziałach czasu, LDA", "nie"],
        [
            "eog_only_lr",
            "kontrola: log-wariancja i średnia kanałów EOG, regresja logistyczna",
            "nie",
        ],
    ],
    ["nazwa w rejestrze", "opis", "walidacja / checkpoint"],
    [4.2, 10.4, 2.4],
)

# =================================================================== 5. controls and ablations
h1("5. Kontrole i ablacje")
P("5.1 Kontrola wycieku ocznego (EOG-only)", H2)
P(
    "Klasyfikator widzi tylko kanały EOG (log-wariancja i średnia w oknie, pasmo 0,5-30 Hz), within-subject, "
    "trening na sesjach treningowych, test na testowych. Jeśli grupowo przewiduje klasę powyżej poziomu losowego, "
    "ruchy oczu korelują ze wskazówką i dekoder EEG może z nich korzystać przez resztki sygnału ocznego. Dostępne "
    "jako osobny skrypt (<font name='DVM'>run_eog_control.py</font>) i jako flaga "
    "<font name='DVM'>--eog-control</font> w każdym runie; werdykt w <font name='DVM'>run_meta.json</font>."
)
P("5.2 Ablacja EOG w dwóch pasmach", H2)
P(
    "Przy 7-30 Hz porównujemy brak usuwania z regresją na kanałach EOG. Metoda highpass (1 Hz) jest tam "
    "równoważna brakowi usuwania, więc porównujemy ją w paśmie szerokim 0,5-30 Hz (dolna krawędź = sprzętowy "
    "filtr 2a/2b), gdzie aktywność oczna jeszcze jest w EEG: none, highpass, regresja. Porównania per model, "
    "zawsze względem none w tym samym paśmie."
)
P("5.3 Ablacja normalizacji i alignmentu", H2)
P(
    "<b>Normalizacja (domyślna)</b>: z-score per kanał w każdej sesji każdej osoby, ze wszystkich jej prób; "
    "usuwa różnice amplitudy między osobami i sesjami. <b>Euclidean Alignment</b> (He i Wu 2020, "
    "doi:10.1109/TBME.2019.2913914): każda próba mnożona przez R<super>-1/2</super>, R to średnia kowariancja prób "
    "sesji; po tym średnia kowariancja każdej osoby to macierz jednostkowa, więc znika też różnica struktury "
    "przestrzennej między osobami. <b>Problem</b>: obie są transduktywne, bo używają całej sesji osoby testowej "
    "(bez etykiet). Wariant <font name='DVM'>norm_fit: first_n</font> liczy statystyki tylko z pierwszych 20 prób "
    "sesji (krótka kalibracja bez etykiet, wykonalna online) i stosuje je do wszystkich. Ablacja: brak, z-score, "
    "EA, z-score z 20 prób, EA z 20 prób; protokoły: within PhysioNet, LOSO 2a/2b, PhysioNet -> 2a, pooled, session."
)
P("5.4 Klasyfikacja binarna i pełna", H2)
P(
    "Lista klas jest kluczem configu (domyślnie lewa i prawa ręka, więc stare configi zostają binarne). 2a: 4 klasy "
    "(L, P, stopy, język); PhysioNet: 4 klasy (L, P, obie pięści, stopy); transfer PhysioNet -> 2a na 3 klasach "
    "wspólnych (L, P, stopy); 2b tylko binarnie. Poziom losowy 1/K wchodzi do progu binomialnego, testu grupowego, "
    "ITR i kontroli EOG. Dokładności o różnym K nie są porównywalne: binarną z pełną porównujemy przez ITR i kappę "
    "Cohena (miara konkursowa 2a), a testy parowane tylko w obrębie tego samego K."
)

# =================================================================== 6. statistics
h1("6. Statystyka")
table(
    [
        [
            "per osoba",
            "dokładny test dwumianowy vs 1/K (Combrisson i Jerbi 2015, doi:10.1016/j.jneumeth.2015.01.010); "
            "n_correct uśrednione po seedach zaokrąglane w dół (test konserwatywny)",
        ],
        ["grupa vs losowy", "jednostronny Wilcoxon znakowanych rang na dokładnościach osób"],
        [
            "porównania par",
            "dwustronny Wilcoxon na tych samych osobach (parowanie po subject_uid), korekta Holma w "
            "obrębie zbioru i liczby klas; efekt: rank-biserial dla par (Kerby 2014, doi:10.2466/11.IT.3.1); "
            "W/T/L: liczba osób lepiej / remis / gorzej",
        ],
        ["wiele warunków", "test Friedmana (>= 3 warunki, osoby z kompletem)"],
        ["przedziały", "95% bootstrap percentylowy po osobach (10 000 losowań)"],
        [
            "miary",
            "dokładność, balanced accuracy, kappa Cohena, ITR Wolpawa (Wolpaw i in. 2002, "
            "doi:10.1016/S1388-2457(02)00057-3), bit/min, akcje na znak, znaki/min",
        ],
        [
            "moc",
            "liczba osób dla t sparowanego (rozkład niecentralny) przy zaobserwowanym SD różnic",
        ],
    ],
    ["element", "metoda"],
    [3.2, 13.8],
)
fig(
    "stats_methods",
    17.5,
    "Rys. 9. Lewy: próg istotności per osoba zależnie od liczby prób testowych i liczby "
    "klas. Środek: ITR w funkcji dokładności. Prawy: ilu osób potrzeba, by wykryć różnicę, przy SD różnic per osoba "
    "zmierzonym dla EEGNet (regresja EOG vs brak).",
)
sd = info.get("sd_diff") or {"bci_iv_2a": float("nan"), "bci_iv_2b": float("nan")}
P(
    f"Odczyt mocy: SD różnic per osoba wyniosło {pct(sd['bci_iv_2a'])} pp w 2a i {pct(sd['bci_iv_2b'])} pp w 2b. "
    "Przy 9 osobach 2a wykrywa w praktyce tylko różnice rzędu 3-4 pp lub większe; dwustronny Wilcoxon przy 9 "
    "osobach nie zejdzie poniżej p = 2/512 = 0,004, a po korekcie Holma przy kilku porównaniach łatwo o brak "
    "istotności. Liczbę testów trzeba ograniczyć do hipotez z Methods; PhysioNet (105 osób) niesie moc.",
    BOX,
)

# =================================================================== 7. typing
h1("7. Od dokładności do pisania: ITR i speller BrainBoard")
P(
    "Model kosztu znaku odwzorowuje mechanikę spellera BrainBoard: kursor sektora i kursor litery chodzą po "
    "pierścieniach i zawsze startują od pozycji 0, mrugnięcie zatwierdza. Założenia (do Methods): każde polecenie "
    "L/P dekodowane poprawnie z prawdopodobieństwem p, niezależnie; błędy poprawiane kolejnymi ruchami (użytkownik "
    "idzie krótszą drogą); mrugnięcie bez fałszywych alarmów; 4 s na akcję. Oczekiwaną liczbę ruchów liczymy "
    "dokładnie jako czas trafienia łańcucha Markowa (<font name='DVM'>src/eval/typing_cost.py</font>)."
)
fig(
    "typing_model",
    17,
    "Rys. 10. Lewy: znaki/min (czarny) i bit/min (czerwony) w funkcji dokładności, układ "
    "statyczny 5x6, litery równo ważone. Prawy: oczekiwana liczba ruchów do celu na pierścieniu 6.",
)
tt = pd.read_csv(TAB / "typing_table.csv")
table(
    [[pct(r.acc), num(r.itr), num(r.actions, 2), num(r.cpm, 2)] for r in tt.itertuples()],
    ["dokładność (%)", "ITR bit/decyzję", "akcje / znak", "znaki / min"],
    [3.5, 3.5, 3.5, 3.5],
)
P(
    "Wniosek: wyciek oka (83,5% zamiast 66,6%) zawyża ITR 4,4 razy, ale szybkość pisania tylko o około 1/3, bo "
    "dwa mrugnięcia na znak i krótkie pierścienie tłumią wpływ błędów MI. To dobry argument do Discussion: ITR "
    "przeszacowuje praktyczną różnicę, a interfejs z zatwierdzaniem mrugnięciem jest odporny na słabszy dekoder."
)

# =================================================================== 8. current results
h1("8. Wyniki na prawdziwych danych: to, co już jest")
P(
    "8.1 Cross-subject wewnątrz zbioru, CSP+LDA i TS+LR (results/unified/within_bipolar3_highpass)",
    H2,
)
P(
    "Montaż bipolar3, 7-30 Hz, EOG highpass (w praktyce bez usuwania), z-score, N-LNSO 5 foldów, seed 0.",
    SMALL,
)


def summary_table(path):
    s = pd.read_csv(path / "summary.csv")
    table(
        [
            [
                r.dataset,
                r.condition.split(":")[1],
                str(r.n_subjects),
                f"{pct(r.mean)} [{pct(r.ci_lo)}, {pct(r.ci_hi)}]",
                pct(r.median),
                f"{pct(r.frac_subjects_significant)}%",
                pval(r.p_group_above_chance),
                num(r.itr_bits),
                num(r.kappa) if pd.notna(r.kappa) else "-",
            ]
            for r in s.itertuples()
        ],
        [
            "zbiór",
            "model",
            "N",
            "średnia [95% CI]",
            "mediana",
            "osoby istotne",
            "p grupa > losowy",
            "ITR",
            "kappa",
        ],
        [2.1, 2.0, 1.0, 3.4, 1.5, 1.8, 2.3, 1.3, 1.3],
    )


def paired_table(path):
    p = pd.read_csv(path / "paired.csv")
    if p.empty:
        return
    table(
        [
            [
                r.dataset,
                f"{r.condition} vs {r.versus}",
                str(r.n_pairs),
                f"{num(100 * r.mean_diff, 2)} [{num(100 * r.diff_ci_lo, 2)}, {num(100 * r.diff_ci_hi, 2)}]",
                f"{r.wins}/{r.ties}/{r.losses}",
                num(r.rank_biserial, 2),
                pval(r.p),
                pval(r.p_holm),
            ]
            for r in p.itertuples()
        ],
        ["zbiór", "porównanie", "N", "różnica pp [CI]", "W/T/L", "r", "p", "p Holm"],
        [2.1, 4.6, 0.9, 3.4, 1.5, 1.0, 1.6, 1.6],
    )


C1 = W / "cmp_within_hp"
if not (C1 / "summary.csv").exists():
    P("<i>(brak results/unified/within_bipolar3_highpass)</i>", SMALL)
else:
    summary_table(C1)
    paired_table(C1)
if all((C1 / f"per_subject_{ds}.png").exists() for ds in ("physionet", "bci_iv_2a", "bci_iv_2b")):
    story.append(
        Table(
            [
                [
                    Image(str(C1 / f"per_subject_{ds}.png"), width=5.6 * cm, height=5.6 * cm * 0.78)
                    for ds in ("physionet", "bci_iv_2a", "bci_iv_2b")
                ]
            ]
        )
    )
P(
    "Rys. 11. Dokładność per osoba (szare linie łączą tę samą osobę), średnia, poziom losowy i próg binomialny.",
    SMALL,
)
P(
    "Odczyt: TS+LR i CSP+LDA nie różnią się istotnie w żadnym zbiorze; PhysioNet przy montażu bipolar3 (3 kanały) "
    "daje około 63%, mniej niż 66,6% przy 21 kanałach ruchowych i EEGNet, co jest spodziewane."
)

P("8.2 EEGNet: regresja EOG vs brak usuwania, 2a i 2b (30 epok, N-LNSO, seed 0)", H2)
C2 = W / "cmp_eegnet_eog"
if (C2 / "summary.csv").exists():
    summary_table(C2)
    paired_table(C2)
    story.append(
        Table(
            [
                [
                    Image(str(C2 / f"per_subject_{ds}.png"), width=5.2 * cm, height=5.2 * cm * 0.9)
                    for ds in ("bci_iv_2a", "bci_iv_2b")
                ]
            ]
        )
    )
P(
    "Rys. 12. EEGNet z regresją EOG i bez, per osoba. Różnice są małe (0,04 pp w 2a i 0,5 pp w 2b) i nieistotne przy 9 osobach. "
    "Pliki starsze niż kolumna subject_uid: parowanie po kolejności ładowania (ten sam zbiór osób w obu runach).",
    SMALL,
)

P("8.3 Koszt pisania z obecnych dokładności", H2)
ty = (
    pd.read_csv(W / "typing/summary.csv")
    if (W / "typing/summary.csv").exists()
    else pd.DataFrame(
        columns=[
            "dataset",
            "condition",
            "n_subjects",
            "acc",
            "itr_bits",
            "bits_per_min",
            "actions_per_char",
            "chars_per_min",
        ]
    )
)
table(
    [
        [
            r.dataset,
            r.condition,
            str(r.n_subjects),
            pct(r.acc),
            num(r.itr_bits),
            num(r.bits_per_min, 2),
            num(r.actions_per_char, 2),
            num(r.chars_per_min, 2),
        ]
        for r in ty.itertuples()
    ],
    ["zbiór", "warunek", "N", "dokładność", "ITR", "bit/min", "akcje/znak", "znaki/min"],
    [2.2, 3.2, 1.0, 1.9, 1.5, 1.7, 2.1, 2.1],
)

# =================================================================== 9. preview
h1("9. Podgląd: nowe metody na prawdziwych danych 2a i 2b (metody klasyczne)")
P(
    "Policzone do tego raportu, lokalnie na CPU: CSP+LDA (2 filtry) i TS+LR, seed 0, BCI IV 2a i 2b. Bez sieci "
    "neuronowych i bez PhysioNet. To sprawdzenie, że nowy kod działa na prawdziwych danych i pierwsze liczby, nie "
    "wynik papera (results/preview).",
    WARN,
)
if (TAB / "preview_session.csv").exists():
    P("9.1 Protokół sesyjny (within-subject, podział konkursowy) i ablacja EOG w dwóch pasmach", H2)
    fig(
        "preview_eog_session",
        17,
        "Rys. 13. Dokładność na sesjach testowych (2a: T->E, 2b: 1-3 -> 4-5), średnia z 9 osób.",
    )
    ps = pd.read_csv(TAB / "preview_session.csv")
    names = {
        "session_no_eog": "7-30 none",
        "session_highpass": "7-30 highpass",
        "session_regression_eog": "7-30 regresja",
        "session_wb_no_eog": "0,5-30 none",
        "session_wb_highpass": "0,5-30 highpass",
        "session_wb_regression_eog": "0,5-30 regresja",
    }
    ps = ps[ps.run.isin(names)]
    piv = ps.assign(w=ps.run.map(names)).pivot_table(
        index=["dataset", "pipeline"], columns="w", values="acc"
    )
    cols = [c for c in names.values() if c in piv.columns]
    table(
        [[a, b] + [pct(piv.loc[(a, b), c]) for c in cols] for a, b in piv.index],
        ["zbiór", "model"] + cols,
        [2.0, 2.0] + [13.0 / max(len(cols), 1)] * len(cols),
    )
    P(
        "Testy parowane (Wilcoxon, Holm w obrębie zbioru), referencja: none w tym samym paśmie:",
        SMALL,
    )
    for name in ("pv_sess_csp_lda_k2", "pv_sess_ts_lr", "pv_wb_csp_lda_k2", "pv_wb_ts_lr"):
        if (W / name / "paired.csv").exists():
            paired_table(W / name)
if (TAB / "preview_eog_verdict.csv").exists():
    P("9.2 Kontrola wycieku ocznego (EOG-only), protokół sesyjny", H2)
    fig(
        "preview_eog_only",
        11,
        "Rys. 14. Dokładność klasyfikatora na samych kanałach EOG, per osoba.",
    )
    v = pd.read_csv(TAB / "preview_eog_verdict.csv")
    table(
        [
            [
                r.dataset,
                pct(r.mean_acc),
                f"{pct(r.min_acc)}-{pct(r.max_acc)}",
                pval(r.p_group),
                f"{r.n_subjects_significant}/{r.n_subjects}",
                "tak" if r.leak else "nie",
            ]
            for r in v.itertuples()
        ],
        ["zbiór", "średnia", "zakres", "p grupa > 50%", "osoby istotne", "wyciek grupowy"],
        [2.5, 2, 2.6, 2.6, 2.6, 2.6],
    )
if (TAB / "preview_norm.csv").exists():
    P("9.3 Ablacja normalizacji i alignmentu, cross-subject LOSO", H2)
    fig("preview_norm", 17, "Rys. 15. Dokładność na nowych osobach przy różnych normalizacjach.")
    nm = pd.read_csv(TAB / "preview_norm.csv")
    piv = nm.pivot_table(index=["dataset", "pipeline"], columns="run", values="acc")
    order = [
        c for c in ("brak", "z-score", "EA", "z-score, 20 prób", "EA, 20 prób") if c in piv.columns
    ]
    table(
        [[a, b] + [pct(piv.loc[(a, b), c]) for c in order] for a, b in piv.index],
        ["zbiór", "model"] + order,
        [2.0, 2.0] + [13.0 / max(len(order), 1)] * len(order),
    )
    P(
        "Testy parowane względem z-score (zcal, eacal: statystyki z pierwszych 20 prób) i test Friedmana:",
        SMALL,
    )
    for name in ("pv_norm_csp_lda_k2", "pv_norm_ts_lr"):
        if not (W / name / "paired.csv").exists():
            continue
        paired_table(W / name)
        o = pd.read_csv(W / name / "omnibus.csv")
        if len(o):
            P(
                "Friedman: "
                + "; ".join(
                    f"{r.dataset}: chi2 = {num(r.chi2, 2)}, p = {pval(r.p)}" for r in o.itertuples()
                ),
                SMALL,
            )
if (TAB / "preview_multiclass.csv").exists():
    P("9.4 Klasyfikacja binarna vs 4 klasy (2a, common22, regresja EOG, sesje)", H2)
    fig("preview_multiclass", 16, "Rys. 16. Dokładność, kappa i ITR: 2 klasy vs 4 klasy.")
    mc = pd.read_csv(TAB / "preview_multiclass.csv")
    table(
        [
            [
                str(r.klasy),
                r.pipeline,
                pct(r.acc),
                num(r.kappa),
                f"{num(r.itr)} [{num(r.itr_lo)}, {num(r.itr_hi)}]",
            ]
            for r in mc.itertuples()
        ],
        ["klasy", "model", "dokładność", "kappa", "ITR [CI]"],
        [2, 3, 3, 3, 6],
    )
    v4 = REPO / "results/preview/session_2a_4class/eog_control/verdict.csv"
    if v4.exists():
        r = pd.read_csv(v4).iloc[0]
        P(
            f"Kontrola EOG-only przy 4 klasach (2a): średnio {pct(r.mean_acc)}% przy poziomie losowym 25% "
            f"(zakres {pct(r.min_acc)}-{pct(r.max_acc)}%), p grupowe {pval(r.p_group)}, "
            f"{int(r.n_subjects_significant)}/{int(r.n_subjects)} osób istotnych indywidualnie.",
            WARN,
        )
PREVIEW_TEXT = Path(__file__).resolve().parent / "notes_preview.txt"
if PREVIEW_TEXT.exists():
    P(PREVIEW_TEXT.read_text(), BOX)

# =================================================================== 10. implementation
h1("10. Implementacja: mapa kodu")
mods = [
    (
        "src/datasets/contract.py",
        "kontrakt: DatasetConfig, RawRecord, UnifiedData, stałe (klasy, montaże, metody EOG)",
    ),
    (
        "src/datasets/pipeline.py",
        "load_dataset: jedyna ścieżka adapter -> epoki; wybór klas; normalizacja; info",
    ),
    (
        "src/datasets/physionet.py",
        "adapter PhysioNet (stary loader EDF), etykiety zależne od runu, wykluczenia",
    ),
    (
        "src/datasets/bnci.py",
        "adapter BNCI 2a/2b: cienki czytnik .mat (blok kalibracji EOG, flagi artefaktów)",
    ),
    (
        "src/datasets/eog.py",
        "usuwanie EOG na sygnale ciągłym: regresja EOG / proxy, highpass, none",
    ),
    ("src/datasets/montage.py", "referencja i montaże bipolar3 / common22 / all"),
    (
        "src/data/normalization.py",
        "z-score, Euclidean Alignment, statystyki z podzbioru prób (first_n)",
    ),
    (
        "src/eval/nlnso.py",
        "N-LNSO, LOSO, minimalna walidacja, agregacja: dokładność, balanced acc., kappa",
    ),
    (
        "src/eval/unified.py",
        "foldy within / cross / pooled, stratyfikacja po zbiorze, limit prób na osobę",
    ),
    (
        "src/eval/sessions.py",
        "within-subject między sesjami, podział konkursowy, walidacja z sesji treningowych",
    ),
    (
        "src/eval/eog_control.py",
        "klasyfikator na samym EOG, K klas, werdykt (test grupowy + binomial per osoba)",
    ),
    (
        "src/eval/pipelines.py",
        "rejestr modeli (CSP+LDA, TS+LR, EEGNet, Shallow, Deep, ...), trening z walidacją",
    ),
    ("src/eval/stats.py", "binomial, bootstrap, Wilcoxon, Holm, Friedman, rank-biserial, ITR, moc"),
    (
        "src/eval/typing_cost.py",
        "koszt znaku w spellerze BrainBoard (łańcuch Markowa na pierścieniach)",
    ),
    ("src/eval/provenance.py", "commit, wersje pakietów, skrót kodu preprocessingu"),
    ("src/eval/resume.py", "zapis i wznawianie części runu"),
    ("scripts/run_unified.py", "główny runner: tryby, flagi, cache epok, kontrola EOG, metadane"),
    (
        "scripts/compare_unified.py",
        "tabele i testy między runami (parowanie po subject_uid, per K), wykresy",
    ),
    ("scripts/typing_cost.py", "ITR, bit/min, akcje/znak, znaki/min per osoba"),
    ("scripts/run_eog_control.py", "samodzielna kontrola EOG-only"),
    ("scripts/fetch_data.py", "pobranie BNCI i PhysioNet, kontrola wersji i plików (preflight)"),
    ("scripts/run_paper_night.sh", "macierz eksperymentów, tryb próbny, logi i status per krok"),
    ("Makefile (paper-*)", "paper-env, paper-fetch, paper-check, paper-smoke, paper, paper-dry"),
]
loc = {}
for f, _ in mods:
    p = REPO / f
    if p.exists() and p.is_file():
        loc[f] = sum(1 for _ in open(p, encoding="utf-8"))
table([[f, str(loc.get(f, "-")), r] for f, r in mods], ["plik", "linie", "rola"], [5.2, 1.2, 10.6])
P(
    f"Testy: {n_tests} testów w 41 plikach, wszystkie na danych syntetycznych (adaptery syntetyczne ze znaną "
    "domieszką EOG, syntetyczne pliki EDF). Sprawdzają m.in.: rozłączność treningu, walidacji i testu w każdym "
    "protokole; że sesja testowa nigdy nie trafia do treningu; wykrycie celowo wstrzykniętego wycieku EOG; "
    "zgodność etykiet PhysioNet z runem; że binarne wyniki nie zmieniają się po dodaniu klas; ręcznie policzone "
    "łańcuchy Markowa; macierz nocną w trybie dry-run. Ruff: bez nowych błędów (stan bazowy repo ma stare E501)."
)

# =================================================================== 11. server
h1("11. Co czeka na serwer")
P("Kolejność na nowej maszynie (katalogi danych poza repozytorium):")
P(
    "make paper-env<br/>make paper-fetch MNE_DATA=/data/mne DATA_DIR=/data/eegmmidb<br/>"
    "make paper-smoke MNE_DATA=/data/mne DATA_DIR=/data/eegmmidb<br/>"
    "make paper MNE_DATA=/data/mne DATA_DIR=/data/eegmmidb",
    CODE,
)
P(
    "paper-fetch pobiera BNCI 2a/2b (MOABB, około 1 GB) i runy wyobrażeniowe PhysioNet 4, 6, 8, 10, 12, 14 "
    "(MNE eegbci, około 1,5 GB) i sprawdza komplet. paper-smoke puszcza całą macierz na 7 osobach, 1 seedzie i "
    "1 epoce i wypisuje czasy kroków. Skrypt nocny przed startem sprawdza wersje (MNE ściśle, bo eog.py używa "
    "prywatnego API) i dane, i przerywa, jeśli czegoś brakuje."
)
P(
    "Uwaga z dzisiejszej kontroli lokalnej: BNCI kompletne (9/9 osób w 2a i 2b), ale lokalna kopia PhysioNet ma "
    "tylko runy L/P (3, 4, 7, 8, 11, 12); do 4 klas brakuje 6, 10, 14.",
    WARN,
)
ph = pd.read_csv(TAB / "matrix_phases.csv")
table(
    [[r.grupa, str(r.runy), f"{r.godz_cpu:.0f}"] for r in ph.itertuples()],
    ["grupa runów", "runy run_unified", "szac. godziny CPU (Mac)"],
    [5, 4, 5],
)
fig(
    "matrix_time",
    12,
    f"Rys. 17. Szacowany czas sieci (EEGNet, Shallow) na lokalnym CPU. Tempo "
    f"{info['rate']:.0f} prób x epok na sekundę zmierzone z logów EEGNet 2a/2b; metody klasyczne trwają sekundy. "
    "Szacunek zgrubny (zakłada podobny koszt Shallow i EEGNet, nie uwzględnia 22 kanałów w common22); na GPU "
    "znacznie krócej, dokładny czas da paper-smoke.",
)
P(
    f"Łącznie {info['n_cmds']} komend w macierzy, w tym 38 runów <font name='DVM'>run_unified</font>. "
    "Największy koszt to ablacja normalizacji (20 runów); jeśli czas będzie problemem, rozsądne cięcie to EEGNet tylko "
    "w LOSO 2a/2b i PhysioNet within, a reszta protokołów metodami klasycznymi (PIPES_NORM, NORM_VARIANTS).",
    BOX,
)
m = pd.read_csv(TAB / "matrix.csv")
mu = m[m.skrypt == "run_unified.py"]
table(
    [
        [r.run, r.tryb, r.config, r.zbiory.replace("bci_iv_", ""), r.pipelines, f"{r.godz_cpu:.1f}"]
        for r in mu.itertuples()
    ],
    ["run", "tryb", "config", "zbiory", "modele", "h CPU"],
    [5.0, 1.4, 3.6, 2.6, 3.3, 1.1],
)
other = m[m.skrypt != "run_unified.py"]
cnt = other.skrypt.value_counts()
P(
    f"Pozostałe kroki ({len(other)}): "
    + ", ".join(f"{k}: {v}" for k, v in cnt.items())
    + ". compare_unified: porównania per model i protokół (ablacja EOG w dwóch pasmach, efekt pasma, normalizacja, "
    "binarna vs pełna, within 2a/2b); typing_cost: koszt pisania per model; run_eog_control: kontrola EOG-only.",
    SMALL,
)

# =================================================================== 12. final config
h1("12. Finalny config")
P("Wspólne ustawienia ewaluacji w macierzy nocnej:")
table(
    [
        ["seedy", "0, 1, 2, 3, 4 (średnia per osoba przed testami)"],
        ["epoki sieci", "50, wybór epoki po val_loss na osobach / próbach walidacyjnych"],
        [
            "foldy",
            "PhysioNet within: 5 foldów N-LNSO; 2a/2b within: LOSO z 2 osobami walidacyjnymi; cross i pooled: "
            "min. 5 osób walidacyjnych; pooled stratyfikowany po zbiorze",
        ],
        [
            "modele",
            "3 kanały: csp_lda_k2, ts_lr, eegnet, shallow; 22 kanały: csp_lda_k4, ts_lr, eegnet, shallow; "
            "4 klasy: csp_lda, ts_lr, eegnet, shallow; ablacja normalizacji: csp_lda_k2, ts_lr, eegnet",
        ],
        [
            "okno, pasmo, fs",
            "0,5-4,0 s po wskazówce; 7-30 Hz (ablacja EOG także 0,5-30 Hz); 160 Hz",
        ],
        [
            "normalizacja",
            "z-score per (osoba, sesja), wszystkie próby (ablacja: none, EA, warianty z 20 prób)",
        ],
        ["wykluczenia PhysioNet", "koellod2023: 88, 89, 92, 100"],
        ["koszt pisania", "układ statyczny 5x6 BrainBoard, 4 s na akcję, mrugnięcie bez błędów"],
    ],
    ["element", "wartość"],
    [3.6, 13.4],
)
rows = []
for f in sorted((REPO / "configs/unified").glob("*.yaml")):
    c = yaml.safe_load(f.read_text())
    d = c["dataset"]
    ov = c.get("dataset_overrides") or {}
    rows.append(
        [
            f.stem,
            d.get("montage", ""),
            d.get("eog", ""),
            "-".join(str(x).rstrip("0").rstrip(".") for x in d.get("band", [])),
            d.get("normalization", "")
            + (f" ({d['norm_fit']} {d.get('norm_calib_trials', '')})" if d.get("norm_fit") else ""),
            ", ".join(d.get("classes", ["left_hand", "right_hand"])).replace("_hand", ""),
            "; ".join(f"{k}: {', '.join(f'{a}={b}' for a, b in v.items())}" for k, v in ov.items())
            or "-",
        ]
    )
table(
    rows,
    ["config", "montaż", "EOG", "pasmo", "normalizacja", "klasy", "nadpisania per zbiór"],
    [3.6, 1.6, 2.2, 1.3, 2.7, 2.2, 3.4],
)
P("Przypięte wersje (requirements-paper.txt, środowisko, na którym przeszły testy; Python 3.13.0):")
pins = [
    ln.split("==")
    for ln in (REPO / "requirements-paper.txt").read_text().splitlines()
    if "==" in ln
]
half = (len(pins) + 1) // 2
table(
    [
        [a, b, *(pins[i + half] if i + half < len(pins) else ["", ""])]
        for i, (a, b) in enumerate(pins[:half])
    ],
    ["pakiet", "wersja", "pakiet", "wersja"],
    [4, 4, 4, 4],
)

# =================================================================== 13. open issues
h1("13. Otwarte kwestie, ryzyka i źródła")
bullets(
    [
        "<b>Moc przy 9 osobach</b> (2a, 2b): różnice poniżej około 3 pp nie do wykrycia; mniej testów, nacisk na PhysioNet "
        "i na wielkości efektu z przedziałami.",
        "<b>Regresja EOG w 2b</b> dopasowywana na całej sesji (brak bloku kalibracji): transduktywnie, bez etykiet. "
        "Do opisania w Methods.",
        "<b>Cache epok sprzed 1 grudnia</b> mógł pochodzić z różnych wersji kodu (klucz bez wersji kodu). Na serwerze "
        "zaczynamy od czystego cache; stare wyniki w results/unified są spójne wewnętrznie, ale porównania między runami "
        "z różnych dni wymagają ostrożności.",
        "<b>Sieci na prawdziwych danych</b> nie przeszły jeszcze przez nowy kod (tylko syntetyczne testy i podgląd "
        "metod klasycznych): paper-smoke na serwerze jest obowiązkowy przed pełnym runem.",
        "<b>Czas</b>: około 330 h CPU dla sieci; potrzebny GPU i ewentualne odchudzenie ablacji normalizacji.",
        "<b>Do zrobienia w kodzie</b>: zapis prawdopodobieństw wszystkich klas, flaga determinizmu torch, PhysioNet "
        "within-subject przez podział po runach, częstości liter z polskiego korpusu dla kosztu pisania.",
        "<b>Tekst</b>: OUTLINE i Methods; nota przy wynikach highpass w docs/datasets.md; weryfikacja cytowań "
        "(Schalk 2004 DOI, Hex-O-Spell, CSP wieloklasowy w MNE).",
    ]
)
P("Źródła", H2)
P(
    "DOI sprawdzone w Crossref: Wolpaw 2002, Tangermann 2012, Kerby 2014; DOI zbioru PhysioNet ze strony zbioru; "
    "pozostałe z docstringów kodu, do ponownej weryfikacji przed submisją.",
    SMALL,
)
bullets(
    [
        "Wolpaw J.R. i in. Brain-computer interfaces for communication and control. Clin Neurophysiol 113:767-791, "
        "2002. doi:10.1016/S1388-2457(02)00057-3",
        "Tangermann M. i in. Review of the BCI Competition IV. Front Neurosci 6, 2012. doi:10.3389/fnins.2012.00055",
        "Kerby D.S. The simple difference formula. Comprehensive Psychology 3, 11.IT.3.1, 2014. doi:10.2466/11.IT.3.1",
        "Schalk G. EEG Motor Movement/Imagery Dataset v1.0.0, PhysioNet, 2009. doi:10.13026/C28G6P",
        "Schalk G. i in. BCI2000: a general-purpose brain-computer interface system. IEEE TBME 51(6):1034-1043, 2004 "
        "(DOI do weryfikacji)",
        "He H., Wu D. Transfer learning for brain-computer interfaces: a Euclidean space data alignment approach. "
        "IEEE TBME 67(2):399, 2020. doi:10.1109/TBME.2019.2913914 (z kodu)",
        "Combrisson E., Jerbi K. Exceeding chance level by chance. J Neurosci Methods 250:126, 2015. "
        "doi:10.1016/j.jneumeth.2015.01.010 (z kodu)",
        "Del Pup F. i in. 2025, N-LNSO, arXiv:2505.13021 (z kodu)",
        "Schirrmeister R.T. i in. Hum Brain Mapp 38:5391, 2017. doi:10.1002/hbm.23730 (z kodu)",
    ],
    SMALL,
)


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DV", 7)
    canvas.setFillColor(colors.HexColor("#777777"))
    canvas.drawString(
        2 * cm,
        1.2 * cm,
        f"Motor imagery: stan projektu, {date.today().strftime('%d.%m.%Y')}, commit {commit}",
    )
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"strona {doc.page}")
    canvas.restoreState()


doc = Doc(
    str(OUT),
    pagesize=A4,
    leftMargin=2 * cm,
    rightMargin=2 * cm,
    topMargin=1.8 * cm,
    bottomMargin=1.8 * cm,
    title="Motor imagery: stan projektu",
    author="KN Neuron",
)
doc.multiBuild(story, onFirstPage=footer, onLaterPages=footer)
print(OUT)
