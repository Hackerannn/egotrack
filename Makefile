PY ?= python

.PHONY: install test lint fmt validate

install:
	$(PY) -m pip install -e ".[models,dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

fmt:
	$(PY) -m ruff format src tests

validate:
	$(PY) -m egotrack.cli validate -c configs/egotrack_v1.yaml
