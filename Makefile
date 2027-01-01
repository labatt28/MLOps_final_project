install:
	uv sync --group dev --group gui --group train

format:
	uv run ruff format .

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

run-api:
	uv run uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

run-gui:
	uv run python -m gui.app

all: install lint test