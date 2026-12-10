.PHONY: eval test

eval:
	python eval/run_eval.py

test:
	python -m pytest -v
