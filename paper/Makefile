.PHONY: pdf clean zip

pdf:
	pdflatex -interaction=nonstopmode main.tex
	bibtex main
	pdflatex -interaction=nonstopmode main.tex
	pdflatex -interaction=nonstopmode main.tex

zip:
	zip -r ijcnn2027_sac_paper.zip main.tex references.bib figures/

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc *.lof *.lot
