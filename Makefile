.DEFAULT_GOAL := help
.PHONY: help setup lint format test check data clean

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

data: ## Download and verify datasets (added in M1)
	@echo "Not implemented yet: the download script arrives in milestone M1." && exit 1

clean: ## Remove caches (keeps data/ and models/)
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
