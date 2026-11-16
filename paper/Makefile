# Build the paper: main text and supplement, joined into the one file people read.
# Needs pdflatex, latexmk, matplotlib and pdfunite (poppler-utils).
all: trajectory-encoder-agent.pdf

generated: make_assets.py ../docs/benchmarks/unified-current/points.csv data/timing_points.csv
	python make_assets.py

%.pdf: %.tex preamble.tex refs.bib fig_overview.tex generated
	latexmk -pdf -interaction=nonstopmode -halt-on-error $<

trajectory-encoder-agent.pdf: main.pdf supplement.pdf
	pdfunite main.pdf supplement.pdf $@

clean:
	latexmk -C main.tex supplement.tex
	rm -f trajectory-encoder-agent.pdf

.PHONY: all clean
