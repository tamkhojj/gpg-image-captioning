.PHONY: install weights verify test run-all exp1 exp2 exp3 exp4 exp5 exp6 exp7 exp8 exp9 clean

install:
	bash scripts/setup_env.sh

weights:
	bash scripts/download_weights.sh

verify:
	python scripts/verify_setup.py

test:
	pytest -v

run-all:
	python main.py --exp all

exp1:
	python main.py --exp 1

exp2:
	python main.py --exp 2

exp3:
	python main.py --exp 3

exp4:
	python main.py --exp 4

exp5:
	python main.py --exp 5

exp6:
	python main.py --exp 6

exp7:
	python main.py --exp 7

exp8:
	python main.py --exp 8

exp9:
	python main.py --exp 9

clean:
	rm -rf outputs/tables/*.csv outputs/tables/*.md outputs/figures/*.png outputs/logs/*
