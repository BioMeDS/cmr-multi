# ============================================================================
# Makefile — one command per pipeline stage for CMR-MULTI.
# Paths/IDs all come from config.yaml; override PY to point at your venv.
# ============================================================================
PY ?= ../.venv/bin/python
SH ?= bash

CINE_DATASETS := Dataset011_CINE_SAX Dataset012_CINE_2CH Dataset013_CINE_4CH
LGE_DATASETS  := Dataset021_LGE_SAX Dataset022_LGE_2CH Dataset023_LGE_4CH Dataset024_LGE_RAS
ALL_DATASETS  := $(CINE_DATASETS) $(LGE_DATASETS)

.PHONY: help data inspect convert convert-cine convert-lge splits verify-labels \
        integrity test smoke clean-nnunet

help:
	@echo "Targets:"
	@echo "  make data           - restore Data/ symlinks (link blobs/ to HF cache)"
	@echo "  make inspect        - milestone-1 data inspection report"
	@echo "  make verify-labels  - assert label maps incl. CINE-SAX swap"
	@echo "  make convert        - build all nnU-Net raw datasets"
	@echo "  make convert-cine / convert-lge"
	@echo "  make integrity      - nnU-Net dataset integrity verification"
	@echo "  make splits         - write patient-grouped splits_final.json"
	@echo "  make test           - run unit tests"
	@echo "  make smoke          - tiny end-to-end wiring test (2-3 cases)"

# --- data ------------------------------------------------------------------
data:
	$(SH) scripts/link_data.sh

inspect:
	$(PY) scripts/00_inspect_data.py

verify-labels:
	$(PY) -m common.label_harmonization

# --- conversion ------------------------------------------------------------
convert: convert-cine convert-lge
convert-cine:
	$(PY) task1_cine/convert_to_nnunet.py
convert-lge:
	$(PY) task2_lge/convert_to_nnunet.py

# Integrity check (run after convert).
integrity:
	$(PY) scripts/verify_integrity.py --datasets $(ALL_DATASETS)

splits:
	$(PY) scripts/make_splits.py --datasets $(ALL_DATASETS)

# --- planning / training (milestone 3) -------------------------------------
hist-bank:
	$(PY) scripts/build_hist_bank.py --datasets $(ALL_DATASETS)

# ResEnc plan + preprocess one dataset, e.g.: make plan DS=Dataset021_LGE_SAX
plan:
	$(PY) task2_lge/train.py plan --datasets $(DS)

# Few-iteration CPU wiring proof, e.g.: make smoke-train DS=Dataset022_LGE_2CH
smoke-train:
	$(PY) task2_lge/train.py train --dataset $(DS) --fold 0 \
		--trainer nnUNetTrainerCMRLGE_smoke --device cpu

# --- inference (milestone 4) -----------------------------------------------
# e.g.: make predict DS=Dataset021_LGE_SAX IN=/path/imagesTs OUT=/path/pred TASK=task2_lge
predict:
	$(PY) $(TASK)/predict.py --dataset $(DS) --in $(IN) --out $(OUT) --postprocess

# --- evaluation (milestone 6) ----------------------------------------------
# e.g.: make evaluate DS=Dataset021_LGE_SAX PRED=/path/pred OUT=/path/results
evaluate:
	$(PY) evaluate.py --dataset $(DS) --pred $(PRED) --out $(OUT)

# --- tests -----------------------------------------------------------------
test:
	$(PY) -m pytest tests/ -q

smoke:
	$(PY) scripts/smoke_test.py

clean-nnunet:
	@echo "Remove nnU-Net raw/preprocessed/results (configured outside repo) by hand."
