PYTHON ?= /opt/homebrew/bin/python3.14

.PHONY: all verify figures pdf clean

all: verify figures pdf

verify:
	$(PYTHON) -u code/verify_all.py

figures:
	$(PYTHON) -u code/verify_all.py --figures

pdf:
	cd paper && /Library/TeX/texbin/pdflatex -interaction=nonstopmode manuscript.tex && \
	/Library/TeX/texbin/bibtex manuscript && \
	/Library/TeX/texbin/pdflatex -interaction=nonstopmode manuscript.tex && \
	/Library/TeX/texbin/pdflatex -interaction=nonstopmode manuscript.tex && \
	/Library/TeX/texbin/pdflatex -interaction=nonstopmode manuscript.tex

clean:
	rm -f paper/*.aux paper/*.bbl paper/*.blg paper/*.log paper/*.out paper/*.fls paper/*.fdb_latexmk
