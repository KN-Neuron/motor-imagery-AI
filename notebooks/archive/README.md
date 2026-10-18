# Archiwum: wczesne eksploracje członków KN Neuron

Notebooki z początku projektu, napisane przez innych członków koła (Julia Szymańska, Paweł Zieba) lub oparte na ich pracy. Zostały w repozytorium jako dokumentacja historii. **Nie są używane w żadnym wyniku ani w `src/eval/`, `scripts/` czy `train.py`**, a ich wyniki nie są podstawą wniosków.

| plik | autor / pochodzenie | co zawiera |
|---|---|---|
| `brain_board_EDA-2.ipynb` | Julia Szymańska | eksploracja danych |
| `brain_board_EDA_JS.ipynb` | Julia Szymańska (wersja w repo: G. Szczepanek) | eksploracja danych; komórka 36 dopasowuje CSP na całych danych przed CV bez grupowania po osobach (wyciek, do weryfikacji) |
| `brain_board_augmentation.ipynb` | Julia Szymańska | augmentacja; komórka 19 używa `StratifiedKFold(shuffle=True)` na epokach wielu osób (przeciek, do weryfikacji). Port do `src/data/augmentation.py` |
| `hjorth_parameters.ipynb` | Paweł Zieba | cechy Hjortha, CV w obrębie osoby |

Autorstwo plików: `git log --follow -- <plik>` (część notebooków została dodana do repo przez G. Szczepanka na podstawie ich plików).
