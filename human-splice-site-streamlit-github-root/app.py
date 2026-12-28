from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st
import torch

from model import CLASS_NAMES, SEQUENCE_LENGTH, SpliceResAttnCNN, encode_dna_sequences


ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = ROOT / "models" / "cnn_best.pt"

st.set_page_config(
    page_title="Splice-Site Explorer",
    page_icon="🧬",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the trained CNN checkpoint...")
def load_model() -> SpliceResAttnCNN:
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}. "
            "Copy cnn_best.pt into the models/ folder."
        )

    model = SpliceResAttnCNN()
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model


def parse_fasta(text: str) -> tuple[list[str], list[str]]:
    """Parse one or more FASTA records; plain sequence text is also accepted."""
    sequences: list[str] = []
    names: list[str] = []
    current_name = "Sequence 1"
    current_parts: list[str] = []

    lines = text.splitlines()
    has_headers = any(line.strip().startswith(">") for line in lines)
    if not has_headers:
        seq = "".join(text.split()).upper()
        return ([seq], ["Sequence 1"]) if seq else ([], [])

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_parts:
                sequences.append("".join(current_parts).upper())
                names.append(current_name)
            current_name = line[1:].strip() or f"Sequence {len(sequences) + 1}"
            current_parts = []
        else:
            current_parts.append("".join(line.split()))

    if current_parts:
        sequences.append("".join(current_parts).upper())
        names.append(current_name)
    return sequences, names


def predict(model: SpliceResAttnCNN, sequences: list[str]):
    x = encode_dna_sequences(sequences)
    with torch.inference_mode():
        logits, attention, _ = model(x)
        scores = torch.softmax(logits, dim=-1)
    return scores.cpu().numpy(), attention.cpu().numpy()


st.title("🧬 Splice-Site Explorer")
st.caption("Human splice-site classification using your trained residual 1D-CNN")

metric_cols = st.columns(3)
metric_cols[0].metric("Input window", "600 bp")
metric_cols[1].metric("Classes", "3")
metric_cols[2].metric("Held-out test Macro-F1", "97.20%")

st.info(
    "This model classifies a **600-base DNA window** into no-splice, acceptor, or donor. "
    "It was trained on centred benchmark windows, with the candidate splice-site region "
    "around position 300. It is not a whole-genome scanning model."
)

st.subheader("1. Submit DNA sequence")
input_mode = st.radio(
    "Input method",
    ["Paste sequence", "Upload FASTA"],
    horizontal=True,
)

with st.form("prediction_form"):
    if input_mode == "Paste sequence":
        raw_text = st.text_area(
            "DNA sequence (A, C, G, T)",
            height=160,
            placeholder="Paste exactly 600 nucleotides here. Line breaks and spaces are ignored.",
        )
    else:
        uploaded = st.file_uploader(
            "Upload a FASTA or TXT file",
            type=["fa", "fasta", "fna", "txt"],
            help="A FASTA file can contain multiple records. Each record must be exactly 600 bp.",
        )
        raw_text = uploaded.getvalue().decode("utf-8") if uploaded else ""

    submitted = st.form_submit_button("Predict splice-site class", type="primary")

if submitted:
    for key in ("splice_predictions", "splice_probabilities", "splice_attention", "splice_names"):
        st.session_state.pop(key, None)
    sequences, names = parse_fasta(raw_text)
    if not sequences:
        st.error("No DNA sequence was provided.")
    else:
        validation_errors = []
        for i, seq in enumerate(sequences):
            if len(seq) != SEQUENCE_LENGTH:
                validation_errors.append(
                    f"{names[i]}: {len(seq)} bases (required: {SEQUENCE_LENGTH})."
                )
            invalid = sorted(set(seq) - set("ACGT"))
            if invalid:
                validation_errors.append(
                    f"{names[i]}: unsupported characters {', '.join(invalid)}."
                )

        if validation_errors:
            st.error("The input did not pass validation.\n\n" + "\n".join(validation_errors))
        else:
            try:
                model = load_model()
                with st.spinner("Running model inference on CPU..."):
                    probabilities, attention = predict(model, sequences)

                rows = []
                for name, probs in zip(names, probabilities):
                    pred_idx = int(probs.argmax())
                    rows.append(
                        {
                            "Sequence": name,
                            "Predicted class": CLASS_NAMES[pred_idx],
                            "Model score (%)": round(float(probs[pred_idx]) * 100, 2),
                            "No-splice (%)": round(float(probs[0]) * 100, 2),
                            "Acceptor (%)": round(float(probs[1]) * 100, 2),
                            "Donor (%)": round(float(probs[2]) * 100, 2),
                        }
                    )

                st.session_state["splice_predictions"] = rows
                st.session_state["splice_probabilities"] = probabilities
                st.session_state["splice_attention"] = attention
                st.session_state["splice_names"] = names
            except FileNotFoundError as exc:
                st.error(str(exc))
            except Exception as exc:
                st.exception(exc)

if "splice_predictions" in st.session_state:
    st.divider()
    st.subheader("2. Prediction results")
    results = st.session_state["splice_predictions"]
    probabilities = st.session_state["splice_probabilities"]
    attention = st.session_state["splice_attention"]
    names = st.session_state["splice_names"]

    st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

    selected = st.selectbox(
        "Inspect sequence",
        options=list(range(len(names))),
        format_func=lambda i: names[i],
    )
    probs = probabilities[selected]
    pred_idx = int(probs.argmax())

    left, right = st.columns([1, 2])
    with left:
        st.metric("Predicted class", CLASS_NAMES[pred_idx])
        st.metric("Top model score", f"{float(probs[pred_idx]) * 100:.2f}%")
        st.caption("Softmax scores are not calibrated probabilities.")
    with right:
        prob_frame = pd.DataFrame(
            {"Model score (%)": probabilities[selected] * 100},
            index=[CLASS_NAMES[i] for i in range(3)],
        )
        st.bar_chart(prob_frame)

    st.subheader("3. Learned attention across the sequence")
    attn_frame = pd.DataFrame(
        {"Attention weight": attention[selected]},
        index=pd.Index(range(SEQUENCE_LENGTH), name="Position (bp)"),
    )
    st.line_chart(attn_frame, height=240)
    st.caption(
        "Attention weights show where this model places learned positional weighting. "
        "They are not causal explanations or nucleotide-level splice-site probabilities."
    )

    csv = pd.DataFrame(results).to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download predictions as CSV",
        data=csv,
        file_name="splice_site_predictions.csv",
        mime="text/csv",
    )

with st.expander("About this model and its evaluation"):
    st.markdown(
        """
        - **Architecture:** multi-scale residual 1D-CNN with dilated convolutions,
          sinusoidal positional encoding, learned attention pooling and global max pooling.
        - **Input encoding:** A=0, C=1, G=2, T=3; one-hot tensor of shape `(N, 4, 600)`.
        - **Classes:** 0 = no-splice, 1 = acceptor, 2 = donor.
        - **Notebook test results:** Macro-F1 = 0.9720, accuracy = 0.9720,
          ROC-AUC (OvR) = 0.9978 on the notebook's held-out chromosome test set.
        - **Known limitation:** the benchmark places splice-site labels in a centred
          600-bp window. Do not interpret this app as a genome-wide site finder.
        """
    )

st.caption(
    "Research/portfolio demonstration only. Not a clinical, diagnostic, or variant-interpretation tool."
)
