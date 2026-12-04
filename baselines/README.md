# Tabular model implementations

This directory contains the code used for the following tabular baselines:

| Model | Training wrapper | Core implementation |
| --- | --- | --- |
| TabM | `tabular_models/TALENT/model/methods/tabm.py` | `tabular_models/TALENT/model/models/tabm.py`, `tabular_models/TALENT/model/lib/tabm/` |
| TabPFN | `tabular_models/TALENT/model/methods/tabpfn.py` | `tabular_models/TALENT/model/models/tabpfn.py`, `tabular_models/TALENT/model/lib/tabpfn/` |
| TabICL | `tabular_models/TALENT/model/methods/tabicl.py` | `tabular_models/TALENT/model/lib/tabicl/` |
| TabTransformer | `tabular_models/TALENT/model/methods/tabtransformer.py` | `tabular_models/TALENT/model/models/tabtransformer.py` |
| FTTransformer | `tabular_models/TALENT/model/methods/ftt.py` | `tabular_models/TALENT/model/models/ftt.py` |
| AMFormer | `tabular_models/TALENT/model/methods/amformer.py` | `tabular_models/TALENT/model/models/amformer.py`, `tabular_models/TALENT/model/lib/amformer/` |
| xRFM | `tabular_models/TALENT/model/classical_methods/xrfm.py` | `tabular_models/xrfm/` |

Only source code and license files are included. Experimental results, datasets, logs, checkpoints, caches, and generated artifacts are excluded. Python comments and standalone documentation strings were removed from the copied sources as requested.

The TALENT-derived files retain the upstream license in `tabular_models/LICENSE`. The bundled xRFM source retains its license in `tabular_models/xrfm-0.2.0.dist-info/licenses/LICENSE`.

## Validation

All included Python files pass `python -m compileall` after comment removal.

## Reproducibility

The complete model settings used in the experiments are documented in
[`model_settings.tex`](model_settings.tex). The table distinguishes learned
models from pretrained in-context models and records architecture, optimizer,
batch-size, preprocessing, context-size, and inference settings.

Shared evaluation settings were stratified 10-fold cross-validation with
random state 42 and a 10% validation split drawn only from each outer training
fold. Trainable neural baselines used at most 100 epochs. Preprocessing was fit
on the inner-training partition only.
