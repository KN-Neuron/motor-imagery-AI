# Audyt repozytorium przed publikacją (gałąź `paper-prep`, HEAD a1bf33e, 2026-12-01)

Zakres: tylko odczyt kodu i wyników z `results/`, testy, `DRY_RUN=1` skryptu nocnego, krótkie testy na danych
syntetycznych (skrypty poza repo). Nic w repo nie zostało zmienione poza tym plikiem. Nie uruchamiałem treningów
ani niczego, co pobiera dane. Stan bazowy: `pytest` 237 passed (212 s), `ruff` 552 błędy (375 E501, 86 E702,
22 F401, reszta drobna; żaden nie dotyczy poprawności). Wersje z `.venv`: mne 1.13.2, scipy 1.18.1,
scikit-learn 1.9.1, torch 2.14.1, pyriemann 0.12, braindecode 1.8.1 (zgodne z `requirements-paper.txt`).

## 1. Streszczenie

Nie znalazłem wycieku etykiet ani osób testowych do treningu, walidacji lub wyboru epoki w żadnym z pięciu
protokołów. Nie znalazłem też błędu, który zmieniałby liczby w paperze. Największe ryzyka dla wniosków są
interpretacyjne i statystyczne, nie inżynierskie.

1. **Teza "84% to głównie oko" nie ma bezpośredniego testu na PhysioNet** (brak kanałów EOG). `docs/results.md` i
   README:214 mówią uczciwie "dowody pośrednie", ale raport PDF (sekcja 1.1: "prawie cały pochodzi z sygnału
   oka") i `docs/paper/TODO.md` formułują to mocniej. Są dwie tanie kontrole, które to wzmocnią (P1, P2 niżej).
2. **Kontrola EOG-only jest węższa, niż jej rola w papierze**: tylko within-subject między sesjami (nie
   cross-subject) i tylko w paśmie 0,5-30 Hz (nie 7-30 Hz jak analiza główna). Wynik "58,8% / 54,5%" nie odpowiada
   na pytanie, czy mapowanie "kierunek wzroku do klasy" uogólnia się między osobami (F2).
3. **Wielokrotne testowanie**: macierz nocna to 41 wywołań `compare_unified.py` (szacunek: około 250 testów
   parowanych), a korekta Holma działa tylko wewnątrz jednego wywołania. Przy 9 osobach najmniejsze możliwe p
   dwustronnego Wilcoxona to 2/512 = 0,0039 (sprawdzone), więc przy rodzinie 13 testów lub większej żadna różnica w
   2a/2b nie przejdzie korekty. Nie ma listy hipotez zdefiniowanej przed runami (F3, F4).
4. **Bootstrap percentylowy dla n = 9 ma pokrycie 89%** zamiast 95% (symulacja, F5): przedziały ufności w 2a/2b są
   zbyt wąskie.
5. **Klucz cache epok pomija pliki, od których zależy adapter PhysioNet** (`src/data/loader.py`, `loading.py`,
   `subjects.py`) oraz wersje mne/moabb: po poprawce w loaderze stare epoki zostałyby użyte po cichu (F6).
6. Konfiguracja (okno 0,5-4 s, pasmo 7-30 Hz, wybór kanałów) była wybrana po obejrzeniu tych samych foldów
   PhysioNet (`docs/results.md` mówi o tym wprost), a metody klasyczne na 2a/2b zostały już obejrzane w
   `results/preview`. Przed runami na serwerze warto zamrozić konfigurację tagiem git i oznaczyć wyniki
   jako eksploracyjne albo konfirmacyjne (F10).
7. Drobne, potwierdzone: adnotacje `BAD/EDGE boundary` są kasowane po sklejeniu runów, więc
   `skip_by_annotation="edge"` nic nie robi (F7); `argmax` jako etykieta zakłada obecność wszystkich klas w treningu
   (F8); brak determinizmu GPU (F11).
8. Zrobione dobrze (sekcja 6): foldy i rozłączność osób, `first_n` naprawdę używa pierwszych prób, mapowanie T1/T2
   zależne od runu, statystyki (Holm, Wilcoxon, rank-biserial, próg binomialny, ITR), model kosztu pisania (zgodny z
   symulacją Monte Carlo), atomowy zapis cache i checkpointów, hash runu.

## 2. Tabela znalezisk

Waga: K = krytyczne (zmienia wyniki lub wnioski), W = ważne (osłabia paper albo reprodukowalność), D = drobne.
Brak znalezisk K. F1 (tekst), F2, F3, F4, F5, F6, F7, F8, F9 (kod), F10, F11, F13, F14 i F15 naprawione po audycie, F18 i F19 sprawdzone w źródłach (253 testy zielone, ruff bez nowych błędów). Koszt: kod / GPU / tekst.

| ID | Kategoria | Waga | plik:linia | Opis i dowód | Skutek dla papera | Poprawka (koszt) | Status |
|---|---|---|---|---|---|---|---|
| F1 | brak | W | docs/results.md:29, README.md:214, raport PDF §1.1, docs/paper/TODO.md:29-33 | PhysioNet nie ma EOG, więc teza oka opiera się na kanałach czołowych (F7/F8 poniżej 4 Hz: 81,3%) i na spadku po wycięciu 0-0,5 s. Kanały F7/F8 niosą też EEG czołowe i wolne potencjały korowe. README i results.md piszą "nie da się rozdzielić", raport PDF pisze "prawie cały to oko". | Recenzent zakwestionuje mocne sformułowanie. | Ujednolicić tekst do "dowody pośrednie"; dodać kontrolę naturalną hands/feet (P1) (kod mały, CPU) | potwierdzone (rozbieżność dokumentów); teza przyczynowa = hipoteza; naprawione (tekst): README, `docs/results.md`, `docs/paper/TODO.md` i źródło raportu (`scripts/report/build_pdf.py`) mówią teraz o dowodach pośrednich i najbardziej prawdopodobnym wyjaśnieniu; dopisane, że F7/F8 rejestrują też czołowe EEG i wolne potencjały korowe, i że kontrola hands/feet jest przygotowana, nie policzona; sam PDF do wygenerowania na nowo (F16) |
| F2 | brak | W | src/eval/eog_control.py:25, scripts/run_unified.py:101-102, scripts/run_paper_night.sh:169 | `eog_control_step` przekazuje tylko `tmin,tmax,classes`, nie `cfg.band`; domyślnie 0,5-30 Hz. Brak wariantu cross-subject (LOSO) i brak pasma 7-30 Hz. Werdykt `leak` to jednostronny Wilcoxon na 9 osobach: brak istotności nie znaczy braku wycieku (2b: zakres 46-81%). | Kontrola nie dotyczy protokołów, w których jest główny wynik (cross-subject, 7-30 Hz). | EOG-only przez `run_nlnso` (LOSO) i z `band=cfg.band` (kod mały, CPU minuty); korelacja per osoba EOG-only vs zysk EEG (P2) | potwierdzone (kod); naprawione: EOG-only w paśmie configu (`run_unified.py`), nowy tryb cross-subject LOSO (`eog_control.py`, `--cross-subject`), w skrypcie nocnym warianty 7-30 Hz i LOSO |
| F3 | zła praktyka | W | scripts/run_paper_night.sh:170-282, docs/paper/TODO.md:119-121 | 41 wywołań `compare_unified.py`; Holm tylko w grupie (zbiór, K) jednego wywołania (`compare_unified.py:172`). Szacunek rodziny: około 250 testów parowanych (56 EOG/pasmo + 56 `compare_within_bnci` + około 116 normalizacja + 20 okno). Min p dla n=9: 0,0039 (test: all-positive diffs). Brak `OUTLINE.md` z hipotezami. | Przy n=9 wiele wyników "istotnych" nie przeżyje korekty na całą rodzinę; ryzyko p-hackingu zarzucanego post hoc. | Lista 3-5 hipotez głównych przed runami, reszta opisowo z rozmiarem efektu (tekst, 0 kodu) | potwierdzone (liczba wywołań); wielkość rodziny to szacunek; naprawione: cztery hipotezy główne ustalone (`docs/paper/HYPOTHESES.md`: oko w EOG-only 2a/2b, wpływ regresji EOG, okno 0-0,5 s PhysioNet vs 2a/2b, kontrola hands/feet), sześć testów z Holmem na całej rodzinie w `scripts/confirmatory_tests.py` (faza `confirm`); reszta porównań opisowa; faza `handsfeet` dodana do skryptu nocnego |
| F4 | błąd (projekt) | W | scripts/run_paper_night.sh:188-190 | `compare_within_bnci` bez `--pipelines` i `--reference`: porównuje wszystkie pary 8 warunków (4 modele x 2 warianty EOG) = 28 par na zbiór, w tym "csp_lda hp" vs "ts_lr reg", które niczego nie testują; Holm po 28. | Zawyżona rodzina, rozmyte wnioski. | Pętla po modelach jak w `compare_session_*` (kod: 3 linie) | potwierdzone (DRY_RUN); naprawione: pętla po modelach w `run_paper_night.sh` (44 porównania w DRY_RUN) |
| F5 | zła praktyka | W | src/eval/stats.py:28-35 | Bootstrap percentylowy po osobach przy n=9: pokrycie 0,892 (symulacja 1500 powtórzeń, N(0,7; 0,08), nominalne 0,95); przedział t: 0,941. | CI w 2a/2b zbyt wąskie (dotyczy `summary.csv`, `report.md`, wykresów). | t-przedział albo bootstrap-t/BCa dla n<30 (kod mały) | potwierdzone (symulacja, rozkład normalny); naprawione: `mean_ci` w `stats.py` (t dla n<30), użyte w skryptach paperowych |
| F6 | zła praktyka | W | scripts/run_unified.py:58-59, src/eval/provenance.py:29 | `PREPROC_MODULES = (src/datasets, src/data/normalization.py)`. Adapter PhysioNet importuje `src/data/loader.py`, `loading.py`, `subjects.py` (physionet.py:15-17), których nie ma w hashu; wersje mne/moabb i zawartość plików też nie. Hash runu (`run_unified.py:242`) obejmuje cały `src`, więc częściowe wyniki się unieważnią, ale epoki z cache pozostaną. | Po poprawce w loaderze PhysioNet runy po cichu użyją starych epok. | Dodać te pliki i wersje bibliotek do klucza (kod: 5 linii) | potwierdzone (wydruk listy hashowanych plików); naprawione: pliki loadera i wersje mne/moabb/numpy/scipy w kluczu cache (`provenance.py`, `run_unified.py`) |
| F7 | błąd (mały) | D | src/datasets/physionet.py:77, src/datasets/bnci.py:98, src/datasets/pipeline.py:83 | `concatenate_raws` dodaje `BAD boundary` i `EDGE boundary`; linie 77 i 98 zostawiają tylko adnotacje cue, więc `skip_by_annotation="edge"` nie działa, a filtr 7-30 Hz przechodzi przez złącza runów. Test: skok DC 50 uV na złączu daje szczyt 6,3 uV vs mediana 4,0 uV 0,1 s przed złączem. | Co najwyżej ostatnia próba runu (okno kończy się około 0,1 s przed końcem nagrania wg opisu zbioru, niesprawdzone na plikach). Szum, nie wyciek: niezależny od klasy. | Filtrować per run przed sklejeniem albo zachować adnotacje edge (kod mały) | mechanizm potwierdzony; skutek hipoteza; naprawione: klucz `keep_boundaries` (adaptery PhysioNet i 2a zostawiają granice runów, filtr nie przechodzi przez złącza), włączony we wszystkich `configs/unified`; domyślnie wyłączony, więc stara ścieżka bez zmian |
| F8 | błąd (nieosiągalny dziś) | D | src/eval/pipelines.py:73, src/eval/nlnso.py:73, src/eval/unified.py:158, src/eval/sessions.py:102 | `pred = proba.argmax(1)` traktuje indeks kolumny jako etykietę; `n_classes = max(y)+1`. Test: trening bez klasy 0 daje `argmax` w {0,1} przy etykietach {1,2}, trafność 0. `eog_control.py:91` robi to poprawnie (`clf.classes_`). | Dziś nieosiągalne (każdy fold ma wszystkie klasy); przy 4 klasach i małych foldach możliwe. | `classes_[argmax]` i `n_classes` z `info["class_names"]` (kod mały) | potwierdzone (test), ryzyko hipotetyczne; naprawione: `predicted_labels` (`classes_[argmax]`) w `nlnso.py`, `unified.py`, `sessions.py`; `classes_` w pipeline'ach |
| F9 | zła praktyka | D | src/eval/sessions.py:91 | Walidacja do wyboru checkpointu w trybie session to losowe 20% prób z tych samych sesji treningowych; sąsiednie próby są skorelowane w czasie, więc strata walidacyjna jest optymistyczna i późniejszy early stopping sprzyja przeuczeniu. Test nigdy nie jest użyty. | Możliwie lekko niższa trafność sieci w protokole sesyjnym; nie wyciek. | Walidacja blokowa (ostatnie 20% chronologicznie lub po runach), przeliczyć sieci (kod mały, GPU) | hipoteza (wpływ niesprawdzony); naprawione w kodzie: `--session-val tail` (`run_unified.py`, domyślnie w `run_paper_night.sh`) bierze jako walidację ostatnie `val_frac` prób każdej klasy w kolejności nagrania, czyli blok na końcu sesji treningowych; stare zachowanie `random` zostaje domyślne w `run_unified.py`; efekt widać dopiero po treningu |
| F10 | zła praktyka | W | docs/results.md:44 ("chosen after looking at results on the same folds"), results/preview/*, docs/datasets.md | Okno, pasmo, kanały dobrane po obejrzeniu foldów PhysioNet. Metody klasyczne na 2a/2b już obejrzane (podgląd). Zmiany configów po podglądzie czynią 2a/2b nie w pełni konfirmacyjnymi. | Rozróżnienie eksploracyjne/konfirmacyjne w Results. | Tag git z zamrożonym configiem przed serwerem (0 kodu); w tabelach oznaczyć status | potwierdzone (dokumenty); naprawione: `run_paper_night.sh` bez `SMOKE`/`DRY_RUN` odmawia startu bez tagu `paper-frozen-*` na HEAD lub ze zmienionym kodem (`ALLOW_UNFROZEN=1` omija); tag zapisany w `run_meta.json` (`provenance.git_state`) i `env/git.txt`; README i `docs/results.md` opisują, co jest eksploracyjne, a co konfirmacyjne; samego tagu nie założyłem |
| F11 | zła praktyka | W | src/eval/pipelines.py:70-71 (brak flag), docs/paper/TODO.md:105 | `grep deterministic|cudnn` w src, scripts, train.py: brak. Test `test_same_seed_same_result_with_data_on_device` działa na CPU. | Liczby GPU nie odtwarzają się co do bitu; średnia z 5 seedów łagodzi. | Flaga `--deterministic` (`use_deterministic_algorithms`, `CUBLAS_WORKSPACE_CONFIG`, seed DataLoadera), opisać w Methods (kod mały) | potwierdzone (grep); naprawione: flaga `--deterministic` (`set_deterministic`), `DETERMINISTIC=1` w skrypcie nocnym; GPU niesprawdzone (brak sprzętu) |
| F12 | zła praktyka | D | src/datasets/eog.py:26-28 | Prywatne `mne.preprocessing._regress._needs_eeg_average_ref_proj`. Zabezpieczone: `fetch_data.py --check` i `test_pinned_versions_match_this_environment` wymuszają mne 1.13.2. | Tylko przy zmianie wersji MNE. | Zostawić, jedno zdanie w Methods | potwierdzone, ryzyko niskie |
| F13 | zła praktyka | D | src/eval/provenance.py:42, scripts/run_unified.py:242, run_meta.json | `git status --untracked-files=no`: nowy, nieśledzony moduł nie ustawia `dirty`. Hash runu obejmuje `src`, ale nie `scripts/`. `run_meta.json` zawiera ścieżki bezwzględne (`/Users/gsk/...`). | Reprodukcja liczb z paperu możliwa po commicie; do publikacji meta warto oczyścić ze ścieżek. | `dirty` z untracked, hash `scripts/run_unified.py`, ścieżki względne (kod mały) | potwierdzone; naprawione: `dirty` obejmuje nieśledzone pliki w `src`, `scripts`, `configs`; hash runu obejmuje `scripts/run_unified.py`; `portable_paths` zapisuje w `run_meta.json` `.` i `~` zamiast ścieżek bezwzględnych |
| F14 | zła praktyka | D | src/eval/stats.py:118 | `wolpaw_itr` zwraca 0 dla p <= 1/K; średnia ITR po osobach z ucięciem w zerze jest wyższa niż ITR(średniej trafności). Opisane w docstringu, ale w tabeli może wprowadzić w błąd. | Mała różnica dla osób przy losowym poziomie. | Podawać obie wartości lub dopisać notę w Results (tekst) | potwierdzone (kod); naprawione: `compare_unified.py` i `typing_cost.py` podają obok średniej ITR także ITR średniej trafności (`itr_of_mean_acc`) z notą; opis CI poprawiony na przedział t poniżej 30 osób |
| F15 | zła praktyka | D | scripts/run_queue.py:121-122 | Wynik kroków `prepare` jest ignorowany: po błędzie cache wszystkie kroki główne uruchomią się równolegle i każdy zbuduje te same epoki (zapis atomowy, więc brak wyścigu, tylko zmarnowany czas i RAM). `%q` z bash może dać `$'..'`, którego `sh` (dash) nie zna, ale tylko dla znaków sterujących. | Marnotrawstwo przy awarii, nie błąd wyników. | Zatrzymać główną kolejkę przy błędzie prepare (kod mały) | potwierdzone (kod); naprawione: kroki, których przygotowanie danych się nie powiodło, są pomijane (kod 125 w `status.tsv`) |
| F16 | brak | W | docs/paper/raport_stanu_2026-12-01.pdf (commit 706a696), docs/paper/TODO.md | Raport jest nieaktualny wobec HEAD: "225 testów" (jest 237), "38 runów" (jest 41), "pary tmin 0 vs 0,5 nie ma w macierzy" (faza `window` już jest). TODO.md:108 (nota o `highpass` w docs/datasets.md) nadal otwarta, a nazwa configu `bipolar3_highpass` sugeruje metodę, która w 7-30 Hz równa się `none`. | Ryzyko rozjazdu liczb w tekście. | Przegenerować raport po runach, zmienić nazwę wariantu lub dodać notę (tekst) | potwierdzone |
| F17 | hipoteza | D | src/datasets/eog.py:49 | `EOGRegression` jest dopasowywana na surowym, niefiltrowanym sygnale. Po regresji korelacja EEG-EOG wciąż 0,147 (2a) i 0,108 (2b) (docs/datasets.md): możliwa niedoregulacja albo skażenie EOG przez EEG. Mój test syntetyczny (dryf random-walk) wyszedł niejednoznaczny i go nie liczę jako dowód. | Niepewność, czy regresja w paśmie użycia jest optymalna. | Dopasować na kopii przefiltrowanej 0,5-30 Hz, porównać korelację resztkową (kod mały, CPU). Literatura: Croft i Barry 2000, doi:10.1016/S0987-7053(00)00055-1 (EOG zawiera EEG, regresja usuwa też sygnał neuronalny) | hipoteza |
| F18 | brak | D | docs/datasets.md, src/data/subjects.py:7-14 | Lista wykluczeń `koellod2023` ma w docstringu "(do weryfikacji)"; brak analizy wrażliwości (none / extended). | Pytanie recenzenta. | Jeden run klasyczny z presetami (CPU) | potwierdzone; sprawdzone źródła (2026-12-02): strona PhysioNet nie zaleca wykluczeń; MOABB pisze, że 88, 92, 100 nagrano w 128 Hz, i ładuje wszystkich po resamplingu; Köllőd i in. 2023 (doi:10.3390/electronics12122743, sekcja 2.1.1) wykluczają 89 (błędne etykiety) oraz 88, 92, 100 (inne czasy próby); preset `koellod2023` zgadza się z artykułem; wykluczenie to praktyka literatury, nie zalecenie autorów zbioru; analiza wrażliwości dopisana jako faza `exclusions` (configi `bipolar3_highpass_excl_none` i `_extended`, CSP i TS w PhysioNet within, porównanie opisowe); przy `none` osoby 88, 92, 100 i tak odpadają na kontroli 128 Hz, więc realnie dochodzi tylko 89; do runu |
| F19 | niesprawdzone | D | src/eval/unified.py (uid), src/datasets/pipeline.py:133 | Czy ta sama osoba występuje w 2a i 2b (oba z Graz, po 9 osób). `subject_uid` zawiera nazwę zbioru, więc nie da się wykryć nakładania; źródła zbiorów, które znam, nie podają rozłączności. | Dotyczy tylko `pooled`. | Zdanie w Limitations lub zapytanie do autorów | niesprawdzone; sprawdzone (2026-12-02): opis 2b mówi, że to 9 osób z badania Leeb i in. 2007 (IEEE TNSRE 15:473-482), opis 2a nie podaje badania źródłowego; żaden opis ani Tangermann i in. 2012 nie mówi, czy osoby się pokrywają; oba zbiory z tego samego laboratorium w Grazu, więc nakładania nie da się wykluczyć; dotyczy tylko protokołu pooled (ta sama osoba mogłaby być w treningu jako 2a i w teście jako 2b); session, LOSO w zbiorze i transfer z PhysioNet bez zmian |

## 3. Wycieki: przepływ danych i werdykt per protokół

Wspólne dla wszystkich protokołów (sprawdzone w kodzie): `_process` w `src/datasets/pipeline.py` działa na jednym
rekordzie (osoba, sesja). Kolejność: referencja, usunięcie EOG, montaż, filtr, resampling, epoki, normalizacja.
Żaden krok nie widzi etykiet (`remove_eog` i `normalize_subject` nie mają argumentu `y`; test
`test_signature_has_no_label_argument`). Kanał EOG nigdy nie trafia do `X` (kontrola w czasie wykonania,
pipeline.py:95). Do `fit` trafiają wyłącznie `X` i `y` (nie `meta`), więc kolejność prób ani flagi artefaktów nie
mogą przecieknąć. Klasy: PhysioNet T1/T2 nazywane według runu (physionet.py:24-33, test
`test_physionet_cue_meaning_depends_on_run`), 2a z `.mat` (1..4), `y` = indeks na liście `classes` z configu
(pipeline.py:106-117).

Transdukcja bez etykiet (świadoma, opisana w TODO i BRIEF): osoba testowa ma z-score z całej własnej sesji
(`norm_fit: all`) i regresję EOG z własnej kalibracji (2a) lub z własnej sesji (2b, fallback). Nie wpływa to na trening,
bo statystyki są liczone per (osoba, sesja). Wariant `first_n` rzeczywiście używa pierwszych 20 prób w kolejności
czasowej: `fit = slice(0, 20)` stosowane po epokowaniu i odrzuceniu artefaktów na tablicy w kolejności zdarzeń
(pipeline.py:124, normalization.py:94-102; test `test_zscore_from_first_trials_uses_only_them`). Uwaga: w 2b regresja EOG
nadal używa całej sesji także w wariancie `first_n` (już opisane w TODO).

Filtr: zero-phase FIR (`causal: false` we wszystkich configach), długość około 1,65 s, więc próbki okna zawierają
informację do około 0,8 s z przyszłości. To nie jest wyciek między osobami ani etykietami, ale protokół nie jest
kauzalny, a docelowe zastosowanie (BrainBoard) jest online (P6).

| Protokół | Przepływ | Werdykt |
|---|---|---|
| within (N-LNSO / LOSO), `nlnso.py:20-84` | podział po `subject_uid`; `assert` rozłączności tr/va/te (nlnso.py:60); `fit(tr, va)`, predykcja na te raz; walidacja z osób treningowych; foldy identyczne dla wszystkich modeli (`split_seed=0`), więc parowanie ma sens | brak wycieku. LOSO na 9 osobach: `min_val=2`, wybór epoki na 2 osobach (szum, nie wyciek) |
| cross (PhysioNet do 2a/2b), `unified.py:83-88` | trening i walidacja wyłącznie z PhysioNet, test = wszystkie osoby zbioru docelowego; limit prób dotyczy tylko treningu (unified.py:149) | brak wycieku. Różnice referencji i montażu między zbiorami to ograniczenie, nie wyciek |
| pooled, `unified.py:16-58, 90-98` | foldy stratyfikowane po zbiorze, walidacja per zbiór; `cap_trials_per_subject` tylko na treningu (walidacja i test bez limitu) | brak wycieku. F19 (ta sama osoba pod dwoma uid) niesprawdzone |
| session, `sessions.py:44-109` | per osoba: trening = sesje treningowe, test = sesje testowe; walidacja = losowe 20% prób z sesji treningowych; test nie wchodzi do `fit` (test `test_cross_session_never_fits_on_test_session`); normalizacja i regresja EOG per sesja | brak wycieku. Walidacja losowa w obrębie sesji jest optymistyczna (F9) |
| EOG-only, `eog_control.py` | te same sesje, te same osoby, te same granice epok co potok EEG (adaptery z tym samym `cfg`); nie stosuje `reject_artifacts` (wszystkie configi mają `false`, więc zbiory prób są takie same); pasmo 0,5-30 Hz niezależnie od configu; wynik zapisywany obok EEG (`eog_control/`, porównanie `eog:eog_only_lr` w `compare_session_*`) | szczelna co do train/test; niepełna co do protokołu i pasma (F2) |
| cache epok | klucz = md5(nazwa, `ds_cfg`, `code_hash`) (run_unified.py:58) | niepełny (F6); zapis atomowy |
| `--resume` / FoldStore | hash = md5(argumenty bez `out/resume/refresh/eog_control`, `cfgs`, `overrides`, `session_split`, hash całego `src`) (run_unified.py:238-242); części w `parts/<hash>/`; klucze `fold{k}_seed{s}` | zmiana dowolnego ustawienia lub kodu w `src` daje nowy katalog, więc mieszanie konfiguracji niemożliwe. Zmiana `scripts/*.py` nie zmienia hasha (F13) |

## 4. Propozycje dla papera (od największego zysku)

Koszt: kod (K), GPU/CPU (R), tekst (T).

| # | Propozycja | Uzasadnienie i źródło | Koszt |
|---|---|---|---|
| P1 | **Kontrola naturalna w PhysioNet: lewa/prawa (cel z boku) vs obie pięści/stopy (cel góra/dół)**, ci sami badani, ten sam sprzęt, ten sam potok. Klasyfikator F7/F8 poniżej 4 Hz i okno 0 vs 0,5 s w obu zadaniach. Jeśli teza oka jest prawdziwa, F7-F8 (poziomy ruch oczu) powinno działać dla L/P, a znacznie słabiej dla góra/dół. | Opis zbioru: PhysioNet, doi:10.13026/C28G6P (DataCite sprawdzone); Schalk i in. 2004, doi:10.1109/TBME.2004.827072 (Crossref sprawdzone: BCI2000). Układ celu w runach 5/6/9/10/13/14 według opisu na stronie zbioru, niesprawdzone na plikach. Mocniejsza przyczynowo niż samo okno. | K mały, R minuty CPU. Najwyższy zysk. |
| P2 | EOG-only także cross-subject (LOSO) i w paśmie 7-30 Hz; korelacja Spearmana per osoba: trafność EOG-only vs różnica EEG bez regresji i z regresją. | Domyka F2; 9 punktów to mało, więc raportować jako opis, nie test. | K mały, R minuty CPU |
| P3 | Lista hipotez głównych (3-5) przed runami, reszta opisowo. Statystyka grupowa zamiast wielu testów parowanych: Friedman + post hoc Nemenyi/Wilcoxon-Holm na całej rodzinie, albo model mieszany po osobach. Demšar 2006, JMLR 7:1-30, jmlr.org/papers/v7/demsar06a.html (nie ma DOI, nie sprawdzone w Crossref). Zastąpić bootstrap percentylowy dla n=9 (F5). | Rozwiązuje F3-F5. | T, K mały |
| P4 | Sanity check na literaturze: odtworzyć CSP/TS na 2a/2b przez MOABB i porównać z opublikowanymi wynikami w tym samym protokole (sesyjnym). Chevallier i in. 2024, arXiv:2404.15319 (DataCite sprawdzone); Jayaram i Barachant 2018, doi:10.1088/1741-2552/aadea0 (Crossref sprawdzone). Dla 2a 4 klasy raportować kappa jak w konkursie: Tangermann i in. 2012, doi:10.3389/fnins.2012.00055 (sprawdzone). Porównywać z konkursem wyłącznie protokołem sesyjnym i miarą kappa na 4 klasach, nie trafnością binarną. | Wiarygodność potoku i prawo do porównań. MOABB jest już zależnością. | K mały, R CPU |
| P5 | Ablacja filtra kauzalnego (`causal: true` jest w configu, nie ma runu). | Zastosowanie online (BrainBoard), zero-phase nie jest wdrażalne (patrz sekcja 3). | K zerowy (config), R mały |
| P6 | Krzywa kalibracji: `norm_calib_trials` w {0, 10, 20, 40, wszystkie} dla z-score i EA; liczba osób treningowych w PhysioNet (10, 25, 50, 100) dla cross-subject. EA: He i Wu 2020, doi:10.1109/TBME.2019.2913914 (sprawdzone). Parametr już istnieje. | Odpowiada na pytanie o kalibrację w klawiaturze i krzywe uczenia. | K zerowy, R CPU/GPU średni |
| P7 | Baseline Riemannowski do transferu: dopasowanie centrów kowariancji (Zanini i in. 2018, doi:10.1109/TBME.2017.2742541, sprawdzone), pyRiemann ma gotowe transformery. | Silniejszy baseline niż EA dla `ts_lr`. | K mały, R CPU |
| P8 | Analiza wrażliwości: pasma (mu 8-13, beta 13-30, 7-30), okna (0,5-3; 1-4), `physionet_exclude` (none / koellod2023 / extended), `common22` vs `bipolar3`, k filtrów CSP. Część jest w macierzy (okno, normalizacja). | Zamyka F18 i pytania recenzentów o wybór parametrów. | K zerowy (configi), R CPU |
| P9 | Interpretowalność: wzorce CSP i mapa istotności EEGNet na 64 kanałach PhysioNet, pokazać wagi czołowe przy "84%" i ruchowe po regresji. Lawhern i in. 2018, doi:10.1088/1741-2552/aace8c (sprawdzone, zawiera wizualizację). | Wizualny dowód tezy oka bez EOG. | K średni, R mały GPU |
| P10 | Blokowa walidacja w protokole sesyjnym (F9) i PhysioNet within-subject między runami R04 do R08/R12 jako dodatkowy protokół zbliżony do sesyjnego (już w TODO.md:106-107). | Uczciwsza selekcja epoki; więcej porównywalności z literaturą within-subject. | K mały, R GPU |
| P11 | Zamrozić config tagiem git, `--deterministic`, seedy klasycznych modeli: CSP i TS są deterministyczne (hipoteza, nie testowałem), więc seedy 0-4 dla nich to pięć identycznych obliczeń; liczyć jeden seed i tak oznaczyć. | F10, F11, oszczędność CPU. | K mały |

## 5. Czego nie sprawdziłem i dlaczego

- Żadnych danych rzeczywistych: brak `MNE_DATA` i `DATA_DIR` w środowisku, a pobieranie jest zabronione. Dlatego F7
  (skutek), sprawdzenie, że run PhysioNet kończy się tuż po oknie, układ celu w runach hands/feet (P1), poprawność
  referencji i montażu na plikach oraz `scripts/fetch_data.py --check` są niesprawdzone.
- Treningów sieci i pełnej macierzy nocnej (tylko `DRY_RUN=1`: 41 wywołań `run_unified.py`, 88 linii). Wyniki w
  `results/preview` i `results/unified` przeczytałem tylko jako liczby; nie odtwarzałem ich.
- Zgodność modelu kosztu pisania z kodem BrainBoard (repozytorium zewnętrzne, nie czytałem). Matematyka
  łańcucha Markowa sprawdzona symulacją Monte Carlo (pierścienie 6, 5, 6; różnica poniżej 0,3%).
- Rozłączność uczestników 2a, 2b i PhysioNet (F19). Reguła zliczania prób z artefaktami w konkursie 2a (czy
  próby oznaczone jako artefakt wchodziły do kappa) przed porównaniem z konkursem trzeba sprawdzić u Tangermanna.
- `scripts/report/`, `analyze_results.py`, `train.py` i stare ścieżki (`src/pipelines`, `src/ba`, notebooki):
  poza zakresem audytu paperowego; raport PDF czytałem tylko w warstwie tekstu pod kątem tez.
- Test syntetyczny regresji EOG na niefiltrowanym sygnale (F17) był niejednoznaczny i nie wspiera ani nie obala
  hipotezy. Zostawiam jako hipotezę.
- Wersje i DOI: Crossref/DataCite potwierdziły wszystkie cytowane tu DOI i arXiv (tytuł i rok); Demšar 2006 nie ma
  DOI i nie sprawdzałem go poza znajomością źródła.

## 6. Co jest zrobione dobrze (sprawdzone)

- Foldy i rozłączność: `nlnso_splits` i `stratified_subject_splits` dają rozłączne tr/va/te po `subject_uid`
  (assert w `run_nlnso`, testy `test_nlnso_each_subject_tested_once_and_disjoint`, `test_fit_never_sees_test_rows`,
  `test_stratified_pooled_folds_balance_datasets`). Walidacja jest losowana z osób treningowych.
- Agregacja: seedy uśredniane per osoba przed testami (`aggregate_trials`), `subject_uid` zapisywany także w
  trybie within, parowanie w `compare_unified.py` po `subject_uid`, odmowa porównania różnych K.
- Statystyka sprawdzona numerycznie: próg binomialny zgadza się z `binom.sf` (n = 45, 120, 144, 288, 720; K = 3, 4);
  Holm daje oczekiwane skorygowane p; rank-biserial zgodny z ręcznym wzorem Kerby'ego (doi:10.2466/11.IT.3.1);
  Wilcoxon przy zerowych różnicach daje dokładne p (scipy 1.18.1); ITR Wolpawa zgodny z liczbami w TODO.md
  (0,081 bit dla 66,6%, 0,354 dla 83,5%); `n_correct_for_test` zaokrągla w dół (konserwatywnie).
- Koszt pisania: czasy trafienia na pierścieniu zgodne z Monte Carlo.
- Skrypt nocny: cytowanie argumentów w tablicach bash (`DD`, `DEV`), kody wyjścia z `PIPESTATUS`, awaria kroku nie
  przerywa macierzy i trafia do `status.tsv`, kolejka równoległa blokuje zapis statusu, cache budowany przed
  równoległymi runami i zapisywany atomowo, `MNE_DATA` wymagane (brak cichego pobierania BNCI).
- Reprodukowalność: `run_meta.json` ma commit, flagę dirty, wersje pakietów, hash kodu i hash runu;
  `requirements-paper.txt` przypina wersje i preflight je sprawdza.
- README i `docs/results.md` oznaczają 66,6% jako eksploracyjne i podają rozbieżności z wcześniejszymi tabelami.
