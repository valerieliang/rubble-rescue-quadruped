all: writeup.pdf short.pdf slides.pdf

%.pdf: %.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error $<

clean:
	latexmk -c
	rm -f *.bbl *.nav *.snm

distclean:
	latexmk -C
	rm -f *.bbl *.nav *.snm
