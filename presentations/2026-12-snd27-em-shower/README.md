# EM shower clustering — 27th SND@LHC Collaboration Meeting

Beamer version of the Slides deck "SciFi shower features: status" (9 Dec 2026),
same order, text, plots and colours. Speaker notes from the deck are kept.

Build (on lxplus):
    make            # -> main.pdf (slides)
    make notes      # -> main-notes.pdf (speaker notes only)

Layout:
- main.tex                 preamble, colours, theme
- sections/00_macros.tex   small layout helpers
- sections/01..05, 99      slides, in deck order; 99 = backup
- notes/<slide-id>.tex     speaker notes exported from the deck
- figures/                 images copied from the deck (figures/SOURCES.txt
                           maps each file to its deck asset); diagrams/ are the
                           deck drawings converted to PDF
- draft-v1/                first draft (built directly from snd-ml-outputs), kept for reference

lxplus TeX has no siunitx, pdfcrop, metropolis or appendixnumberbeamer.
