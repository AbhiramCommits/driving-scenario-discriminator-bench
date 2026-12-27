.PHONY: reproduce reproduce-quick test

# Run the synthetic sweep from scratch. For nuScenes see README.md.
reproduce:
	python -m experiments.run_benchmark --write-throughput

# Fast sanity version (1 config x CNN).
reproduce-quick:
	python -m experiments.run_benchmark --quick

test:
	pytest -q
