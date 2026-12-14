TARGET = milestone_report

all: $(TARGET).pdf

$(TARGET).pdf: $(TARGET).tex references.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(TARGET).tex

clean:
	latexmk -C $(TARGET).tex

.PHONY: all clean
