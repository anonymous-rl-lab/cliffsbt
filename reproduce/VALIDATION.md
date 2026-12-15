# Release validation

Generalization Cliffs, manuscript v18. GitHub review release v18.1, Python distribution `bt-monitor==1.6.1+v18.1`. The installation and publication reconstruction were tested on Linux with Python 3.12.16.

- A fresh install from the repository ZIP passed the dependency check, the installed `bt-monitor spec` command, the method example and 76 repository tests. The lightweight Python source distribution also passed its 52 core tests.
- `python scripts/reproduce.py quick --verify` checked 693 source records and 238 links from paper assets to inputs. All 239 numerical and regression outputs matched the archived reference bytes. The certificate checks passed all 12 case groups.
- All 14 PDFs matched the final manuscript figures in extracted text, page dimensions and RGB pixels at both 72 and 144 dpi. All 14 companion PNGs matched their reference pixels. All 52 tables matched the final manuscript across 883 ordered header and data rows. Ten accompanying source CSVs matched the paper package byte for byte.
- A separate CPU replay fitted 100 initial and 50 updated HIS7 models from the fixed cases, repeated the weight restorations and regenerated four source tables. All 325 rows matched within the stated tolerances. The largest absolute numerical difference was below `8.2e-8`.
- A fresh local Git clone preserved every distributed file and its SHA-256 digest. `FILE_MANIFEST.sha256` covers each file except the manifest itself.

The quick reconstruction uses the supplied records. The HIS7 training replay is a separate command. The RF fixed-192 and 20-window update comparisons can be recalculated from supplied records. Their original training generators are unavailable. The [paper index](../docs/PAPER_RESULTS.md) identifies the evidence provided for each result.
