# Security Notes

- SDD is a read-only discovery tool. It does not modify scanned files.
- The scanner runs with the permissions of the current Linux user and does not bypass filesystem access controls.
- Reports contain source file paths and potentially sensitive findings. Keep report directories private.
- Detected values are masked by default. Use `--show-values` only for authorized review, and never commit sensitive reports to public repositories.
- Built-in detection patterns are stored in `patterns.toml`. Custom regex rules can be provided through `--patterns`. Only use trusted configuration files.
- Custom regex patterns may cause excessive CPU usage. Validation and execution timeouts reduce this risk but cannot eliminate it.
- spaCy models, Tesseract language packs, and external document-processing tools should be installed from trusted sources.
- OCR is enabled by default and processes files locally. No external OCR service is required.
- Resource limits and timeouts provide partial protection against malformed files, malicious documents, and excessive resource consumption.
- SDD does not guarantee complete file coverage or the absence of sensitive information.
- SDD does not implement telemetry, external API calls, or automatic data uploads.

This document is an initial security overview and will be updated as implementation and testing progress.