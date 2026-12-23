.PHONY: demo compare test lint

demo:
	python -m fedsimsup demo --rounds 30 --plot

compare:
	python -m fedsimsup compare --rounds 30 --plot

test:
	python -m pytest

lint:
	python -m ruff check fedsimsup scripts tests
