.PHONY: test inference lint check benchmark
test:
	python -m pytest -q -m 'not inference'
inference:
	python -m pytest -q -m inference
lint:
	python -m ruff check .
check: lint test
benchmark:
	PYTHONPATH=. python scripts/benchmark_storage.py --scales 10000 50000 100000 200000 500000 1000000 --output docs/storage-benchmark.json

.PHONY: setup start web doctor
setup:
	./scripts/setup.sh
start:
	./scripts/start.sh service
web:
	./scripts/start.sh web
doctor:
	./scripts/start.sh doctor
