# Build the paper and its supplement. Needs pdflatex, latexmk and matplotlib.
all: generated main.pdf supplement.pdf

generated: make_assets.py ../docs/benchmarks/unified-current/points.csv data/timing_points.csv
	python make_assets.py

%.pdf: %.tex preamble.tex refs.bib fig_overview.tex generated
	latexmk -pdf -interaction=nonstopmode -halt-on-error $<

clean:
	latexmk -C main.tex supplement.tex

.PHONY: all clean
