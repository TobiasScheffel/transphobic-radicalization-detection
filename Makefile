.DEFAULT_GOAL := help
.PHONY: help setup lint format test check data prepare audit clean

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

clean: ## Remove caches (keeps data/ and models/)
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
