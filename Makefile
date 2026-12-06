PYTHON ?= $(shell command -v /opt/homebrew/bin/python3.14 2>/dev/null || command -v python3)
PDFLATEX ?= $(shell command -v /Library/TeX/texbin/pdflatex 2>/dev/null || command -v pdflatex)
BIBTEX ?= $(shell command -v /Library/TeX/texbin/bibtex 2>/dev/null || command -v bibtex)

.PHONY: all verify figures pdf clean

all: verify figures pdf

verify:
	$(PYTHON) -u code/verify_all.py

figures:
	$(PYTHON) -u code/verify_all.py --figures

pdf:
	cd paper && $(PDFLATEX) -interaction=nonstopmode manuscript.tex && \
	$(BIBTEX) manuscript && \
	$(PDFLATEX) -interaction=nonstopmode manuscript.tex && \
	$(PDFLATEX) -interaction=nonstopmode manuscript.tex && \
	$(PDFLATEX) -interaction=nonstopmode manuscript.tex

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.fls paper/*.fdb_latexmk
