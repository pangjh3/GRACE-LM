.PHONY: all figures clean
all:
	latexmk -xelatex -halt-on-error -interaction=nonstopmode main.tex
figures:
	python3 charts.py
clean:
	latexmk -c main.tex
