PY ?= python

.PHONY: install test lint fmt validate validate-results demo-previews

install:
	$(PY) -m pip install -e ".[models,dev]"

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests scripts

fmt:
	$(PY) -m ruff format src tests scripts

validate:
	$(PY) -m egotrack.cli validate -c configs/egotrack_v1.yaml

validate-results:
	$(PY) scripts/validate_results.py --root outputs/experiments_v3 --strict

demo-previews:
	$(PY) scripts/render_demo_previews.py
