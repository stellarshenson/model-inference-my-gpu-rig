.PHONY: clean data lint format requirements upgrade build sync_data_up sync_data_down sync_models_up sync_models_down test docs docs_serve register_environment preflight

#################################################################################
# GLOBALS                                                                       #
#################################################################################

PROJECT_DIR := $(shell dirname $(realpath $(lastword $(MAKEFILE_LIST))))
PROJECT_NAME = gpu-inference
MODULE_NAME = gpu_inference
PYTHON_VERSION = 3.12
PYTHON_INTERPRETER = python

# Set SKIP_VERSION_INCREMENT=1 to skip auto-bumping the patch version in install/build
SKIP_VERSION_INCREMENT ?= 0

#################################################################################
# STYLES                                                                        #
#################################################################################

MSG_PREFIX = \033[1m\033[36m>>>\033[0m
WARN_PREFIX = \033[33m>>>\033[0m
ERR_PREFIX = \033[31m>>>\033[0m
WARN_STYLE = \033[33m
ERR_STYLE = \033[31m
HIGHLIGHT_STYLE = \033[1m\033[94m
OK_STYLE = \033[92m
NO_STYLE = \033[0m

#################################################################################
# ENVIRONMENT CONFIGURATION                                                     #
#################################################################################

# unified environment name for all managers
ENV_NAME = gpu-inference
# uv configuration
VENV_PATH = $(PROJECT_DIR)/.venv
TRAIN_VENV_PATH = $(PROJECT_DIR)/.venv-train
SERVE_VENV_PATH = $(PROJECT_DIR)/.venv-serve
MISTRAL_VENV_PATH = $(PROJECT_DIR)/.venv-mistral
CPU_VENV_PATH = $(PROJECT_DIR)/.venv-cpu
VLLM_CPU_VENV_PATH = $(PROJECT_DIR)/.venv-vllm-cpu
UV_OPTS =

#################################################################################
# COMMANDS                                                                      #
#################################################################################
## Install Python dependencies
.PHONY: requirements
requirements:
	@echo "$(MSG_PREFIX) installing requirements with uv"
	uv $(UV_OPTS) sync --python $(PROJECT_DIR)/.venv --extra dev
## Upgrade Python dependencies to latest versions
.PHONY: upgrade
upgrade:
	@echo "$(MSG_PREFIX) upgrading packages with uv"
	uv $(UV_OPTS) sync --python $(PROJECT_DIR)/.venv --extra dev --upgrade

## Delete all compiled Python files
clean:
	@echo "$(MSG_PREFIX) removing cache and compiled files"
	@find . -type f -name "*.py[co]" -delete
	@find . -type d -name '__pycache__' -exec rm -r {} +
	@find . -type d -name '*.egg-info' -exec rm -r {} +
	@find . -type d -name '.ipynb_checkpoints' -exec rm -r {} +
	@find . -type d -name '.pytest_cache' -exec rm -r {} +
	@echo "$(MSG_PREFIX) removing dist and build directory"
	@rm -rf build dist

## Restore .env from encrypted .env.enc (or create empty)
.env:
	@if [ -f ".env.enc" ]; then \
		echo "$(MSG_PREFIX) decrypting .env.enc"; \
		openssl enc -d -aes-256-cbc -pbkdf2 -in .env.enc -out .env || { rm -f .env; echo "$(ERR_PREFIX) $(ERR_STYLE)decryption failed$(NO_STYLE)"; exit 1; }; \
	else \
		echo "$(MSG_PREFIX) creating empty .env"; \
		touch .env; \
	fi

## Encrypt .env to .env.enc (AES-256)
.env.enc: .env
	@echo "$(MSG_PREFIX) encrypting .env"
	@openssl enc -aes-256-cbc -pbkdf2 -in .env -out .env.enc
	@echo "$(OK_STYLE)>>> .env.enc file successfully created$(NO_STYLE)"

## Lint using ruff (use `make format` to do formatting)
lint:
	@echo "$(MSG_PREFIX) linting the sourcecode"
	uvx ruff format --check
	uvx ruff check

## Format source code with ruff
format:
	@echo "$(MSG_PREFIX) formatting the sourcecode"
	uvx ruff check --fix
	uvx ruff format
## Run tests
test:
	@echo "$(MSG_PREFIX) checking for tests"
	@$(PROJECT_DIR)/.venv/bin/pytest --collect-only ./tests > /dev/null 2>&1; RESULT="$$?"; \
	if [ "$$RESULT" != "5" ]; then \
		echo "$(MSG_PREFIX) executing python tests"; \
		$(PROJECT_DIR)/.venv/bin/pytest --cov -v ./tests; \
	else \
		echo "$(WARN_PREFIX) $(WARN_STYLE)WARNING: no tests present$(NO_STYLE)"; \
	fi
#################################################################################
# UV ENVIRONMENT MANAGEMENT                                                     #
#################################################################################

## Preflight check for required tools
preflight:
	@if ! command -v $(PYTHON_INTERPRETER) >/dev/null 2>&1; then \
		echo "$(ERR_PREFIX) $(ERR_STYLE)ERROR: $(PYTHON_INTERPRETER) not found$(NO_STYLE)"; \
		echo "$(ERR_PREFIX) $(ERR_STYLE)install Python from https://www.python.org/downloads/$(NO_STYLE)"; \
		exit 1; \
	fi

## Set up Python interpreter environment
create_environment: preflight
	@if [ -d "$(PROJECT_DIR)/.venv" ]; then \
		echo "$(MSG_PREFIX) virtual environment already exists at $(HIGHLIGHT_STYLE).venv$(NO_STYLE). Skipping creation."; \
	else \
		if ! command -v uv >/dev/null 2>&1; then \
			echo "$(MSG_PREFIX) installing uv"; \
			pip install -q uv; \
		fi; \
		echo "$(MSG_PREFIX) creating uv virtual environment"; \
		uv $(UV_OPTS) venv -q --python $(PYTHON_VERSION); \
		echo "$(MSG_PREFIX) new uv virtual environment created. Activate with:"; \
		echo "$(MSG_PREFIX) Windows: $(HIGHLIGHT_STYLE).\\\.venv\\\Scripts\\\activate$(NO_STYLE)"; \
		echo "$(MSG_PREFIX) Unix/macOS: $(HIGHLIGHT_STYLE)source ./.venv/bin/activate$(NO_STYLE)"; \
		echo "$(MSG_PREFIX) installing dependencies"; \
		uv $(UV_OPTS) pip install -q --python $(PROJECT_DIR)/.venv -e ".[dev]"; \
		if command -v nb_venv_kernels >/dev/null 2>&1; then \
			echo "$(MSG_PREFIX) registering Jupyter kernel for $(HIGHLIGHT_STYLE)$(ENV_NAME)$(NO_STYLE)"; \
			nb_venv_kernels register --name $(ENV_NAME) $(PROJECT_DIR)/.venv >/dev/null 2>&1; \
			echo "$(OK_STYLE)>>> Kernel registered successfully$(NO_STYLE)"; \
		else \
			echo "$(MSG_PREFIX) registering Jupyter kernel with ipykernel"; \
			$(PROJECT_DIR)/.venv/bin/python -m ipykernel install --user --name=$(ENV_NAME) --display-name "Python [uv env:$(ENV_NAME)]"; \
			echo "$(OK_STYLE)>>> Kernel registered as $(ENV_NAME)$(NO_STYLE)"; \
		fi; \
	fi

## Create the training environment
train_environment: preflight
	@echo "$(MSG_PREFIX) creating training environment at $(HIGHLIGHT_STYLE).venv-train$(NO_STYLE)"
	@echo "$(MSG_PREFIX) syncing training requirements"
	UV_PROJECT_ENVIRONMENT=$(TRAIN_VENV_PATH) uv $(UV_OPTS) sync --python $(PYTHON_VERSION) --extra train

## Create the serving environment
serve_environment: preflight
	@echo "$(MSG_PREFIX) creating serving environment at $(HIGHLIGHT_STYLE).venv-serve$(NO_STYLE)"
	@echo "$(MSG_PREFIX) syncing serving requirements"
	UV_PROJECT_ENVIRONMENT=$(SERVE_VENV_PATH) uv $(UV_OPTS) sync --python $(PYTHON_VERSION) --extra serve --inexact
	uv $(UV_OPTS) pip install --python $(SERVE_VENV_PATH)/bin/python --no-deps gptqmodel==7.14.0
	uv $(UV_OPTS) pip install --python $(SERVE_VENV_PATH)/bin/python --no-deps defuser==0.0.35 device-smi==0.5.7 logbar==0.4.16 pypcre==0.6.6 tokenicer==0.0.30 cython==3.3.2 threadpoolctl==3.8.0 diskcache==5.6.3
	uv $(UV_OPTS) pip install --python $(SERVE_VENV_PATH)/bin/python --no-deps cmake==4.5.1 scikit-build-core==1.1.2 pathspec==1.1.1 pyproject-metadata==0.12.1
	PATH=$(SERVE_VENV_PATH)/bin:$$PATH uv $(UV_OPTS) pip install --python $(SERVE_VENV_PATH)/bin/python --no-deps --no-build-isolation llama-cpp-python==0.3.38

## Create the Mistral 5 Nano serving environment (vLLM nightly)
mistral_environment: preflight
	@echo "$(MSG_PREFIX) creating Mistral 5 Nano serving environment at $(HIGHLIGHT_STYLE).venv-mistral$(NO_STYLE)"
	@echo "$(MSG_PREFIX) syncing Mistral 5 Nano serving requirements"
	UV_PROJECT_ENVIRONMENT=$(MISTRAL_VENV_PATH) uv $(UV_OPTS) sync --python $(PYTHON_VERSION) --extra mistral

## Create the ONNX Runtime CPU environment (input: requirements/cpu.in)
cpu_environment: preflight
	@echo "$(MSG_PREFIX) creating CPU runtime environment at $(HIGHLIGHT_STYLE).venv-cpu$(NO_STYLE)"
	uv $(UV_OPTS) venv -q --allow-existing --python $(PYTHON_VERSION) $(CPU_VENV_PATH)
	UV_INDEX_STRATEGY=unsafe-best-match uv $(UV_OPTS) pip install --python $(CPU_VENV_PATH)/bin/python -r requirements/cpu.in

## Create the vLLM CPU environment, vLLM built from source with VLLM_TARGET_DEVICE=cpu (input: src/scripts/build_vllm_cpu.sh)
vllm_cpu_environment: preflight
	@echo "$(MSG_PREFIX) creating vLLM CPU environment at $(HIGHLIGHT_STYLE).venv-vllm-cpu$(NO_STYLE)"
	VENV=$(VLLM_CPU_VENV_PATH) PYTHON_VERSION=$(PYTHON_VERSION) bash src/scripts/build_vllm_cpu.sh

## Remove previously created environment
remove_environment:
	@echo "$(MSG_PREFIX) removing uv virtual environment at $(HIGHLIGHT_STYLE).venv$(NO_STYLE)"
	@echo "$(MSG_PREFIX) unregistering Jupyter kernel $(HIGHLIGHT_STYLE)$(ENV_NAME)$(NO_STYLE)"
	@if command -v nb_venv_kernels >/dev/null 2>&1; then \
		nb_venv_kernels unregister $(PROJECT_DIR)/.venv >/dev/null 2>&1 || true; \
	else \
		jupyter kernelspec uninstall -y $(ENV_NAME) >/dev/null 2>&1 || true; \
	fi
	@-rm -rf ~/.local/share/jupyter/kernels/$(ENV_NAME) 2>/dev/null || true
	@rm -rf $(PROJECT_DIR)/.venv
	@echo "$(OK_STYLE)>>> Environment removed$(NO_STYLE)"
## Register Jupyter kernel for the environment
register_environment:
	@if [ ! -d "$(PROJECT_DIR)/.venv" ]; then \
		echo "$(ERR_PREFIX) $(ERR_STYLE)ERROR: uv virtual environment not found at .venv. Run 'make create_environment' first$(NO_STYLE)"; \
		exit 1; \
	fi
	@if command -v nb_venv_kernels >/dev/null 2>&1; then \
		echo "$(MSG_PREFIX) registering Jupyter kernel for $(HIGHLIGHT_STYLE)$(ENV_NAME)$(NO_STYLE)"; \
		nb_venv_kernels register --name $(ENV_NAME) $(PROJECT_DIR)/.venv >/dev/null 2>&1; \
		echo "$(OK_STYLE)>>> Kernel registered successfully$(NO_STYLE)"; \
	else \
		echo "$(MSG_PREFIX) registering Jupyter kernel with ipykernel"; \
		$(PROJECT_DIR)/.venv/bin/python -m ipykernel install --user --name=$(ENV_NAME) --display-name "Python [uv env:$(ENV_NAME)]"; \
		echo "$(OK_STYLE)>>> Kernel registered as $(ENV_NAME)$(NO_STYLE)"; \
	fi

## Install src modules (editable)
install: create_environment requirements clean increment_version_number .env

	@echo "$(MSG_PREFIX) installing $(MODULE_NAME) in editable mode"
	@uv $(UV_OPTS) pip install -q --python $(PROJECT_DIR)/.venv -e .
	@echo "$(OK_STYLE)>>> $(MODULE_NAME) installed$(NO_STYLE)"

## Build package
build: clean install test
	@echo "$(MSG_PREFIX) building $(MODULE_NAME)"
	$(PROJECT_DIR)/.venv/bin/python -m build --wheel

## Increment build number (skip with SKIP_VERSION_INCREMENT=1)
increment_version_number:
	@if [ "$(SKIP_VERSION_INCREMENT)" = "1" ]; then \
		echo "$(MSG_PREFIX) skipping version increment (SKIP_VERSION_INCREMENT=1)"; \
	else \
		echo "$(MSG_PREFIX) incrementing build number"; \
		$(PROJECT_DIR)/.venv/bin/python -c "import re; c=open('pyproject.toml').read(); m=re.search(r'version = \"(\\d+)\\.(\\d+)\\.(\\d+)\"',c); v=f'{m[1]}.{m[2]}.{int(m[3])+1}'; c=re.sub(r'version = \"\\d+\\.\\d+\\.\\d+\"',f'version = \"{v}\"',c,count=1); open('pyproject.toml','w').write(c); print('New version:',v)"; \
	fi

#################################################################################
# PROJECT RULES                                                                 #
#################################################################################
## Make dataset
data: requirements
	@echo "$(MSG_PREFIX) generating dataset"
	$(PYTHON_INTERPRETER) src/gpu_inference/dataset.py

BENCH_URL ?= http://127.0.0.1:8011
BENCH_MODEL ?= qwen38-flash-next
BENCH_LABEL ?= $(BENCH_MODEL)

## Run the repeatable codegen benchmark against an OpenAI-compatible endpoint (BENCH_URL, BENCH_MODEL, BENCH_LABEL)
bench_codegen:
	@echo "$(MSG_PREFIX) codegen benchmark $(BENCH_LABEL) at $(BENCH_URL)"
	@mkdir -p reports/results/codegen
	$(PYTHON_INTERPRETER) src/scripts/qbench_codegen.py --url $(BENCH_URL) --model $(BENCH_MODEL) \
		--label $(BENCH_LABEL) --out reports/results/codegen/$(BENCH_LABEL).json

## Run the agentic codegen benchmark (Meta-Harness agent, Harbor task) against an OpenAI-compatible endpoint
bench_agent:
	@echo "$(MSG_PREFIX) agentic codegen benchmark $(BENCH_LABEL) at $(BENCH_URL)"
	@mkdir -p reports/results/codegen
	tmp/agent-bench/.venv-mh/bin/python src/scripts/qbench_agent.py --url $(BENCH_URL) --model $(BENCH_MODEL) \
		--label $(BENCH_LABEL) --out reports/results/codegen/agent-$(BENCH_LABEL).json

GRAVITON_TF_DIR = $(PROJECT_DIR)/configs/terraform/graviton-bench
INSTANCE_TYPE ?= t4g.medium
INGRESS_CIDR ?= $(shell curl -fsS https://checkip.amazonaws.com | tr -d '[:space:]')/32
# self-termination deadline: kept from the state while the instance exists, else apply start + 70 min
GRAVITON_EXPIRY = $$(terraform -chdir=$(GRAVITON_TF_DIR) output -raw expiry 2>/dev/null | grep -xE '[0-9-]{10}T[0-9:]{8}Z' || date -u -d '+70 min' +%Y-%m-%dT%H:%M:%SZ)

## Apply the graviton-bench AWS Graviton instance in DeLaval dev (INSTANCE_TYPE, INGRESS_CIDR)
graviton_bench_up:
	@echo "$(MSG_PREFIX) graviton-bench apply: $(HIGHLIGHT_STYLE)$(INSTANCE_TYPE)$(NO_STYLE)"
	@test -d $(GRAVITON_TF_DIR)/.terraform || terraform -chdir=$(GRAVITON_TF_DIR) init -input=false
	terraform -chdir=$(GRAVITON_TF_DIR) apply -auto-approve -input=false \
		-var "instance_type=$(INSTANCE_TYPE)" -var "ingress_cidr=$(INGRESS_CIDR)" -var "expiry=$(GRAVITON_EXPIRY)"

# destroy does not use the ingress value; a fixed one keeps teardown independent of checkip
## Destroy every graviton-bench AWS resource
graviton_bench_down:
	@echo "$(MSG_PREFIX) graviton-bench destroy"
	@test -d $(GRAVITON_TF_DIR)/.terraform || terraform -chdir=$(GRAVITON_TF_DIR) init -input=false
	terraform -chdir=$(GRAVITON_TF_DIR) destroy -auto-approve -input=false \
		-var "ingress_cidr=127.0.0.1/32" -var "expiry=$(GRAVITON_EXPIRY)"

GRAVITON_LAMBDA_TF_DIR = $(PROJECT_DIR)/configs/terraform/graviton-lambda
GRAVITON_LAMBDA_REGION ?= eu-west-1
GRAVITON_LAMBDA_PROFILE ?= delaval-dev-saml
IMAGE_URI ?=
MEMORY_SIZE ?= 3538
CREATE_FUNCTION ?= $(if $(IMAGE_URI),true,false)
# expiry tag: kept from the state while resources exist, else apply start + 180 min
GRAVITON_LAMBDA_EXPIRY = $$(terraform -chdir=$(GRAVITON_LAMBDA_TF_DIR) output -raw expiry 2>/dev/null | grep -xE '[0-9-]{10}T[0-9:]{8}Z' || date -u -d '+180 min' +%Y-%m-%dT%H:%M:%SZ)

## Apply the graviton-bench AWS Lambda arm64 function in the account of GRAVITON_LAMBDA_PROFILE (IMAGE_URI, MEMORY_SIZE; no IMAGE_URI: ECR repository only)
graviton_lambda_up:
	@echo "$(MSG_PREFIX) graviton-lambda apply: create_function=$(HIGHLIGHT_STYLE)$(CREATE_FUNCTION)$(NO_STYLE) memory=$(MEMORY_SIZE) region=$(GRAVITON_LAMBDA_REGION) profile=$(GRAVITON_LAMBDA_PROFILE)"
	@test -d $(GRAVITON_LAMBDA_TF_DIR)/.terraform || terraform -chdir=$(GRAVITON_LAMBDA_TF_DIR) init -input=false
	terraform -chdir=$(GRAVITON_LAMBDA_TF_DIR) apply -auto-approve -input=false -var "create_function=$(CREATE_FUNCTION)" \
		-var "image_uri=$(IMAGE_URI)" -var "memory_size=$(MEMORY_SIZE)" -var "expiry=$(GRAVITON_LAMBDA_EXPIRY)" \
		-var "region=$(GRAVITON_LAMBDA_REGION)" -var "profile=$(GRAVITON_LAMBDA_PROFILE)"

## Destroy every graviton-bench AWS Lambda resource (function, role, log group, ECR repository with its images)
graviton_lambda_down:
	@echo "$(MSG_PREFIX) graviton-lambda destroy: region=$(GRAVITON_LAMBDA_REGION) profile=$(GRAVITON_LAMBDA_PROFILE)"
	@test -d $(GRAVITON_LAMBDA_TF_DIR)/.terraform || terraform -chdir=$(GRAVITON_LAMBDA_TF_DIR) init -input=false
	terraform -chdir=$(GRAVITON_LAMBDA_TF_DIR) destroy -auto-approve -input=false -var "expiry=$(GRAVITON_LAMBDA_EXPIRY)" \
		-var "region=$(GRAVITON_LAMBDA_REGION)" -var "profile=$(GRAVITON_LAMBDA_PROFILE)"

#################################################################################
# Self Documenting Commands                                                     #
#################################################################################

.DEFAULT_GOAL := help

define PRINT_HELP_PYSCRIPT
import re, sys; \
lines = sys.stdin.read(); \
matches = re.findall(r'\n## ([^\n]+)\n(?!\.PHONY)([a-zA-Z_.][a-zA-Z0-9_.-]*):', lines); \
matches = sorted(matches, key=lambda x: x[1].lower()); \
print('\nAvailable rules:\n'); \
print('\n'.join(['\033[36m{:25}\033[0m{}'.format(*reversed(match)) for match in matches])); \
print()
endef
export PRINT_HELP_PYSCRIPT

## Print the list of available commands
help:
	@$(PYTHON_INTERPRETER) -c "$${PRINT_HELP_PYSCRIPT}" < $(MAKEFILE_LIST)

# EOF
