#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_NAME = MD_estresse
VENV_DIR = .venv
PYTHON_INTERPRETER = $(shell if [ -x "$(VENV_DIR)/bin/python" ]; then echo "$(VENV_DIR)/bin/python"; else echo "python3"; fi)
PIP_BIN = $(shell if [ -x "$(VENV_DIR)/bin/pip" ]; then echo "$(VENV_DIR)/bin/pip"; else echo "pip3"; fi)
RUFF_BIN = $(shell if [ -x "$(VENV_DIR)/bin/ruff" ]; then echo "$(VENV_DIR)/bin/ruff"; else echo "ruff"; fi)

#################################################################################
# COMMANDS                                                                      #
#################################################################################

## Create local virtual environment
.PHONY: create_environment
create_environment:
	python3 -m venv $(VENV_DIR)
	@echo ">>> Virtual environment created at $(VENV_DIR). Activate with:"
	@echo ">>> source $(VENV_DIR)/bin/activate"

## Install Python dependencies in editable mode
.PHONY: requirements
requirements:
	$(PIP_BIN) install -e .

## Delete all compiled Python files
.PHONY: clean
clean:
	find . -type f -name "*.py[co]" -delete
	find . -type d -name "__pycache__" -delete

## Lint using ruff (use `make format` to do formatting)
.PHONY: lint
lint:
	$(RUFF_BIN) format --check
	$(RUFF_BIN) check

## Format source code with ruff
.PHONY: format
format:
	$(RUFF_BIN) check --fix
	$(RUFF_BIN) format

## Run unit and integration tests
.PHONY: test
test:
	$(PYTHON_INTERPRETER) -m pytest tests -v

#################################################################################
# PROJECT RULES (CRISP-DM PIPELINE)                                             #
#################################################################################

## Audit and preprocess CLAS physiological blocks
.PHONY: data
data:
	$(PYTHON_INTERPRETER) -m module_MDestresse.dataset

## Segment signals into 30s windows and extract physiological features
.PHONY: features
features:
	$(PYTHON_INTERPRETER) -m module_MDestresse.features

## Train, evaluate (LOSO + Wilcoxon) and save best model
.PHONY: train
train:
	$(PYTHON_INTERPRETER) -m module_MDestresse.modeling.train

## Generate publication-ready figures
.PHONY: plots
plots:
	$(PYTHON_INTERPRETER) -m module_MDestresse.plots

## Run full end-to-end CRISP-DM pipeline
.PHONY: pipeline
pipeline:
	$(PYTHON_INTERPRETER) -m module_MDestresse.pipeline

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = '\n'.join([line for line in sys.stdin]); \
matches = re.findall(r'\n## (.*)\n[\s\S]+?\n([a-zA-Z_-]+):', lines); \
print('Available rules:\n'); \
print('\n'.join(['{:25}{}'.format(*reversed(match)) for match in matches]))
endef
export PRINT_HELP_PYSCRIPT

help:
	@$(PYTHON_INTERPRETER) -c "${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)
