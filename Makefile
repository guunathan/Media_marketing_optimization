PYTHON ?= python

.PHONY: setup lint format test migrate status

setup:
	$(PYTHON) -m pip install -e ".[dev,collect]"

lint:
	ruff check src tests
	ruff format --check src tests

format:
	ruff format src tests
	ruff check --fix src tests

test:
	pytest

migrate:
	mmo migrate

status:
	mmo status
