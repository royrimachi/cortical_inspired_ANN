.PHONY: sync lint format format-check type test test-prep test-extract test-model check hooks

sync:
	uv sync --all-packages

lint:
	uv run ruff check .

format:
	uv run ruff check --fix .
	uv run ruff format .

format-check:
	uv run ruff check .
	uv run ruff format --check .

type:
	uv run mypy

test-prep:
	cd cortical_v2_prep && uv run pytest -q

test-extract:
	cd brain_data_extraction && uv run pytest -q

test-model:
	cd nn_model && uv run pytest -q -m "not slow"

test: test-prep test-extract test-model

check: lint type test

hooks:
	uv run pre-commit install
