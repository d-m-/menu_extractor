PYTHON ?= python

.PHONY: check
check:
	$(PYTHON) -m unittest discover -s tests
	$(PYTHON) dev_checks.py
	$(PYTHON) -m compileall menu_extractor_core.py menu_extractor_cli.py menu_extractor_gui.py dev_checks.py
