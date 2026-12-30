# Manuscript figures

* `drawio/` – editable sources of the method diagrams (Figures 1, 3 and 4 of the manuscript); open with app.diagrams.net.
* `scripts/` – Python scripts that redraw all figures:
  * `make_from_export.py` – image thumbnails and the annotation-audit figure from the exported arrays;
  * `make_diagrams.py` + `diagram_lib.py` – method diagrams (writes both `.drawio` and `.pdf`);
  * `make_figures.py` – data figures from the result tables.

The scripts expect a `data/` folder next to `scripts/` with the result tables and exported arrays. Aggregate tables are in
`../results`; per-patient tables and image arrays contain patient-derived data and are available on request.
