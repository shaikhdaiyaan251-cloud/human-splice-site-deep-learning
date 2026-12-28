# Human Splice-Site Explorer

A Streamlit application for three-class human splice-site window classification using the trained residual 1D-CNN from `01_splice_site_bioinfo_dl.ipynb`.

## GitHub layout

Upload the **contents of this ZIP** directly to the root of your GitHub repository. Do not upload an enclosing folder.

```text
repository-root/
├── app.py
├── model.py
├── requirements.txt
├── README.md
├── .gitignore
└── models/
    └── cnn_best.pt
```

The model checkpoint filename must remain exactly `cnn_best.pt`.

## Run locally (Windows PowerShell)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Upload the files in this project directly to the root of a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and branch `main`.
3. Set **Main file path** to `app.py`.
4. In Advanced settings, select Python **3.13**.
5. Deploy.

## Model and input contract

- Input: exactly 600 DNA bases per sequence.
- Accepted alphabet: A, C, G and T only; ambiguous bases such as N are rejected.
- One-hot channel order: A=0, C=1, G=2, T=3; tensor shape `(N, 4, 600)`.
- Classes: 0 = no-splice, 1 = acceptor, 2 = donor.
- Model: multi-scale residual 1D-CNN with dilated convolutions, sinusoidal positional encoding, learned attention pooling and global max pooling.
- The notebook's reported held-out benchmark results are Macro-F1 0.9720, accuracy 0.9720 and one-vs-rest ROC-AUC 0.9978. These are results on that benchmark split, not guarantees on unrelated sequences.
- The app is a fixed-window classifier for centred benchmark sequences. It is not a genome-wide splice-site locator.
- Softmax outputs are uncalibrated model scores, not calibrated probabilities.
- Attention weights show learned positional weighting. They are not causal explanations or nucleotide-level splice-site probabilities.

## Scope

Research and portfolio demonstration only. Not a clinical, diagnostic, or variant-interpretation tool.
