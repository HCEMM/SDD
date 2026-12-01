# Architecture

SDD is a standalone, read-only Linux CLI tool for detecting potential personal identifiers in files and directories.

`cli.py` manages command-line arguments, detector selection, NER models, OCR settings, and reporting options. `engine.py` handles file processing, identifier detection, validation, and local multiprocessing. `ocr.py` provides offline OCR using Tesseract and Poppler.

Detection patterns are stored in `patterns.toml` and loaded through `patterns.py`. Users can also provide additional custom regex rules through `--patterns`.

Built-in detectors include EMAIL, PHONE, TAJ, DOB, and PERSON. All are enabled by default, with Hungarian as the default language for NER and OCR.

SDD uses Python `ProcessPoolExecutor` for parallel processing on the local machine. It does not depend on Slurm, SSH, or cluster infrastructure.

The scanner produces two CSV reports: `findings.csv` and `errors.csv`. Detected values are masked by default, and individual files without findings or errors are not included in the reports.

Scanning is sample-based by default, with configurable character and PDF page limits. Full-content scanning can be requested where supported, subject to resource and safety constraints.

This document is an initial architectural overview and will be updated as implementation and testing progress.