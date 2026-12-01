PACOTE LaTeX — Métodos Numéricos Aplicados

Arquivos:
- main.tex
- sections/00_abstract.tex
- sections/01_introduction.tex
- sections/02_methods.tex
- sections/03_results.tex
- sections/04_conclusions.tex
- sections/05_appendix.tex
- references.bib
- figures/ (copiar aqui os PDFs correspondentes do repositório)

Compilação:
  pdflatex main.tex
  bibtex main
  pdflatex main.tex
  pdflatex main.tex

As figuras utilizadas são arquivos PDF já existentes no repositório do projeto.
Copie os PDFs nomeados no arquivo figures/FIGURES_REQUIRED.txt para esta pasta
preservando os nomes. A pasta figures/results contém gráficos de resultados;
as figuras de domínio e discretização estão diretamente em figures/.
