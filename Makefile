SHELL := /bin/bash
.SHELLFLAGS := -o pipefail -c
.DEFAULT_GOAL := help
.PHONY: help setup lint format test check data prepare audit train-baseline evaluate embed-baseline train-encoder evaluate-encoder score-llm evaluate-llm safeguard-notebook score-veem evaluate-veem golden-sample clean

UV ?= uv

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*## "}; {printf "  %-12s %s\n", $$1, $$2}'

setup: ## Create the virtual environment from the lockfile
	$(UV) sync --locked

lint: ## Run ruff lint and format checks
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format: ## Auto-format and auto-fix lint issues
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test: ## Run the test suite
	$(UV) run pytest

check: lint test ## Run everything CI runs

data: ## Download TIDEs and verify its checksum
	$(UV) run python scripts/download_data.py

prepare: data ## Deduplicate and build grouped / leave-one-platform-out splits
	$(UV) run python scripts/prepare_data.py

audit: prepare ## EDA + leakage audit -> reports/m1/REPORT.md
	$(UV) run python scripts/audit_data.py

train-baseline: prepare ## Train M2 baselines on all split schemes (~2 min)
	$(UV) run python scripts/train_baselines.py

evaluate: ## Evaluate saved predictions -> reports/m2/REPORT.md (~3 min)
	$(UV) run python scripts/evaluate.py

embed-baseline: prepare ## M3: frozen-encoder embeddings + LogReg (~15 min on CPU)
	@mkdir -p logs
	$(UV) run python scripts/embed_baselines.py 2>&1 | tee logs/embed_baseline.log

train-encoder: prepare ## M3: fine-tune mmBERT-small on all split schemes (~1 h on CPU)
	@mkdir -p logs
	$(UV) run python scripts/train_encoder.py 2>&1 | tee logs/train_encoder.log

evaluate-encoder: ## M3: evaluate encoders vs M2 baselines -> reports/m3/REPORT.md (needs train-baseline)
	$(UV) run python scripts/evaluate.py --config configs/m3.yaml

score-llm: prepare ## M4: score all items with policy-based LLMs on CPU (resumable, several hours)
	@mkdir -p logs
	$(UV) run python scripts/score_llm.py 2>&1 | tee logs/score_llm.log

evaluate-llm: ## M4: evaluate LLM classifiers vs trained models -> reports/m4/REPORT.md (needs M2, M3)
	$(UV) run python scripts/evaluate.py --config configs/m4.yaml

score-veem: ## M4c: score all items with Qwen3-1.7B under the VEEM policy (~1 h on CPU)
	$(UV) run python scripts/score_llm.py --config configs/m4c.yaml

evaluate-veem: ## M4c: AT vs VEEM policy -> reports/m4c/REPORT.md and CONSTRUCTS.md (needs M2-M4, score-veem)
	$(UV) run python scripts/evaluate.py --config configs/m4c.yaml
	$(UV) run python scripts/compare_policies.py --config configs/m4c.yaml

golden-sample: ## Golden set: stratified sample + offline annotation page -> data/golden/ (ids in reports/golden/)
	$(UV) run python scripts/build_golden.py --config configs/golden.yaml

safeguard-notebook: ## M4: rebuild the Kaggle notebooks for gpt-oss-safeguard (full run, effort pilot) from the policy
	$(UV) run python scripts/build_safeguard_notebook.py

clean: ## Remove caches (keeps data/ and models/)
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
