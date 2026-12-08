# Saudi Office Doc AI: receipt extraction evaluation (local CPU only)
PY ?= .venv/bin/python
MODEL_URL = https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL = models/qwen2.5-1.5b-instruct-q4_k_m.gguf
MODEL_SHA = 6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e
MODEL_NAME = llama-qwen2.5-1.5b-instruct-q4_k_m

.PHONY: setup data model ocr gold mutations tune eval score test demo screenshots run all

setup:            ## venv + pinned deps (needs apt: tesseract-ocr tesseract-ocr-ara)
	python3 -m venv .venv && $(PY) -m pip install -r requirements-eval.txt && $(PY) -m pip install -e . --no-deps

data:             ## public datasets at pinned revisions (~1.3 GB) + the CORU images used
	$(PY) scripts/download_data.py --coru 200

model:            ## Qwen2.5-1.5B-Instruct Q4_K_M GGUF (~1.1 GB), checksum-verified
	mkdir -p models && [ -f $(MODEL) ] || curl -L -o $(MODEL) $(MODEL_URL)
	echo "$(MODEL_SHA)  $(MODEL)" | sha256sum -c -

ocr:              ## local OCR once, cached in eval/ocr/ (RapidOCR for CORD/SROIE, Tesseract ara+eng for CORU)
	$(PY) scripts/ocr_cache.py cord_dev sroie_dev coru_ar40 cord_test sroie_test

gold:
	$(PY) scripts/export_gold.py

mutations:        ## seeded arithmetic mutations of CORD test OCR text
	$(PY) scripts/make_mutations.py

tune:             ## dev-only runs (CORD validation + SROIE train); appends to eval/TUNING_LOG.md
	$(PY) scripts/tune_dev.py --provider rules --note "make tune"
	$(PY) scripts/tune_dev.py --provider llama --note "make tune"

eval:             ## SLOW (~3 h of model time on 8 CPU cores; resumable): held-out runs, baseline + local model
	@if pgrep -af 'locust|loadtest' >/dev/null; then echo "a load test is running; wait for it"; exit 1; fi
	$(PY) scripts/run_eval.py --provider rules
	$(PY) scripts/run_eval.py --provider llama

score:            ## metrics + CIs + chart from committed predictions (no model needed)
	$(PY) scripts/score.py --model $(MODEL_NAME) --baseline regex-ocr-rules
	$(PY) scripts/write_results_md.py

test:
	$(PY) -m pytest -q -m "not slow"

demo:
	$(PY) -m streamlit run review_app.py

screenshots:
	$(PY) scripts/screenshot_review.py

run: score test   ## the default reproducible check: rescore committed predictions + run tests

all: data model ocr gold mutations eval score test
