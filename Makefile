.PHONY: test reproduce clean
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1

test:
	uv run --offline --frozen pytest -q

reproduce:
	uv run --offline --frozen python scripts/reproduce_tables.py

clean:
	rm -f build/tables.md build/tables.json
