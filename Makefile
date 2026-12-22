# Reproduce every table and figure in docs/results.md from raw PhysioNet data.
# usage: make reproduce DATA_DIR=/path/to/physionet   (local EDF files S###R##.edf)
PY ?= python
DATA_DIR ?=
CONFIG ?= configs/benchmark.yaml
CFG_DATA = $(if $(DATA_DIR),--data-dir $(DATA_DIR),)

.PHONY: all reproduce benchmark simulate report test env paper-env paper-fetch paper-check paper-smoke paper paper-dry paper-report post-hoc
all:  # every experiment from scratch + figures + results/final/REPORT.md (GPU, hours); PHASES="..." selects phases
	bash scripts/run_all.sh

reproduce: benchmark simulate report

benchmark:
	$(PY) scripts/run_benchmark.py --config $(CONFIG) --out results/main $(CFG_DATA)

simulate:
	$(PY) scripts/run_simulations.py --config $(CONFIG) --out results/sim --trials results/main/per_trial.csv $(CFG_DATA)

report:
	$(PY) scripts/make_report.py --main results/main --sim results/sim --out docs/results.md

test:
	$(PY) -m pytest -q

env:  # record the exact environment next to the results
	$(PY) -m pip freeze > results/environment.txt

# ---- paper: PhysioNet + BCI IV 2a / 2b (scripts/run_paper_night.sh) ----
# make paper-env && make paper-fetch MNE_DATA=/data/mne DATA_DIR=/data/eegmmidb \
#   && make paper-smoke ... && make paper ...   (MNE_DATA and DATA_DIR outside the repository)
MNE_DATA ?=
PAPER_ENV = MNE_DATA=$(MNE_DATA) DATA_DIR=$(DATA_DIR)

paper-env:  # exact package versions of the tested environment (install the CUDA torch build first on GPU)
	$(PY) -m pip install -r requirements-paper.txt

paper-fetch:  # download BNCI 2a/2b into MNE_DATA and PhysioNet imagery runs into DATA_DIR, then check
	$(PAPER_ENV) $(PY) scripts/fetch_data.py --physionet-dir $(DATA_DIR)

paper-check:  # versions and data only, no network
	$(PAPER_ENV) $(PY) scripts/fetch_data.py --check $(CFG_DATA)

paper-smoke: test paper-check  # whole matrix on 7 subjects, 1 seed, 1 epoch (minutes): timings in results/paper_smoke
	$(PAPER_ENV) SMOKE=1 bash scripts/run_paper_night.sh

paper:  # the full matrix (GPU, long): results/paper; resumable, run in tmux or with nohup
	$(PAPER_ENV) bash scripts/run_paper_night.sh

paper-dry:  # print every command of the full matrix
	DRY_RUN=1 $(PAPER_ENV) bash scripts/run_paper_night.sh

paper-report:  # status report PDF from existing results (no training); REPORT_PY needs reportlab
	PY=$(PY) bash scripts/report/make_report.sh

post-hoc:  # every post hoc analysis after paper-frozen-v2 + the executed notebook (needs results/paper); resumable
	$(PAPER_ENV) bash scripts/run_post_hoc.sh
