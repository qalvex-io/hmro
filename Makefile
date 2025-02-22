.PHONY: test lint lint-fix format check run clean

test:
	pytest tests/ -v

lint:
	ruff check optimizer/ experiments/ tests/
	mypy optimizer/ experiments/

lint-fix:
	ruff check --fix optimizer/ experiments/ tests/

format:
	ruff format optimizer/ experiments/ tests/

check: lint test

run:
	python main.py

run-demo:
	cd demo && make up

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
