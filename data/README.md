# Data directory

`raw/` holds the downloaded CGMacros files. It is ignored by git because the archive is large and license-controlled (CC BY-NC-SA 4.0).

To download, run `python scripts/download_cgmacros.py` from the repository root. No separate preprocessing step is needed: `scripts/run_ode_folds.py` builds the 5-minute table in memory using the transformer side's preprocessing code (`transformer/src/glucoformer/data/cgmacros.py`).
