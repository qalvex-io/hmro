.PHONY: test lint format run clean

test:
	pytest tests/ -v

lint:
	ruff check optimizer/
	mypy optimizer/

format:
	ruff format optimizer/ tests/

run:
	python main.py

run-demo:
	cd demo && make up

clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
