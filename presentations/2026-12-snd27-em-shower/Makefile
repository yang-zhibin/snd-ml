main.pdf: main.tex sections/*.tex notes/*.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

notes: main.pdf
	pdflatex -jobname=main-notes "\\PassOptionsToClass{notes=only}{beamer}\\input{main}"

clean:
	latexmk -C
