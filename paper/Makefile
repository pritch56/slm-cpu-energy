# Build the manuscript with latexmk (ships with MiKTeX/TeX Live).
LATEXMK ?= latexmk

.PHONY: pdf clean

pdf: main.pdf

main.pdf: main.tex refs.bib
	$(LATEXMK) -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	$(LATEXMK) -C
