# Splice-Site Explorer — Streamlit App

This app serves the custom `SpliceResAttnCNN` from `01_splice_site_bioinfo_dl.ipynb`.
The trained `cnn_best.pt` checkpoint is included in `models/`.

## Run locally (Windows PowerShell)

Use Python 3.11–3.13. From this folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

If PowerShell blocks environment activation, call the environment's executable directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository and upload the contents of this folder.
2. Make sure `models/cnn_best.pt` is included in the repository.
3. Open https://share.streamlit.io, connect GitHub, select the repository and branch, and set `app.py` as the entrypoint.
4. Deploy.

## Model and input contract

- Architecture: multi-scale residual 1D-CNN with dilated convolutions, sinusoidal positional encoding, learned attention pooling and global max pooling.
- Input: exactly 600 bases per sequence, containing only A, C, G and T.
- One-hot channel order: A=0, C=1, G=2, T=3.
- Labels: 0 = no-splice, 1 = acceptor, 2 = donor. The notebook verifies this mapping using strand-aware canonical motifs.
- The benchmark uses centred windows, with the labelled candidate splice-site region around positions 298–302 (0-based). This is a three-class window classifier, not a genome-wide splice-site scanner.
- Notebook held-out test results: Macro-F1 0.9720, accuracy 0.9720 and OvR ROC-AUC 0.9978. These are benchmark results, not guarantees on external sequences.
- Softmax outputs are uncalibrated model scores, not calibrated probabilities.
- Attention is a learned positional weighting distribution, not a causal explanation or nucleotide-level splice-site probability.

## Checkpoint verification

The included checkpoint was loaded with `strict=True` against the app's model definition. All 69 state-dictionary entries matched. A CPU inference smoke test on a synthetic 600-base sequence returned three class scores and 600 attention weights.

## Scope and disclaimer

Research/portfolio demonstration only. Not a clinical, diagnostic, or variant-interpretation tool.
