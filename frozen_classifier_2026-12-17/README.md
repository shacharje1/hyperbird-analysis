# Frozen defense vs disease classifier (17 Dec 2026)

A dated record of a classifier that was fixed before the experiment it will be tested on was inoculated.

- `SHA256SUMS`: checksums of the original frozen files, including the written test specification and the expected-performance tables, which are not in this repository.
- `models.npz`: the frozen model, byte for byte (its checksum matches `SHA256SUMS`).
- `frozen_classifier.py`, `manifest.json`: the code and the model description with local paths replaced by `/path/to/analysis`, so their checksums differ from `SHA256SUMS`.
