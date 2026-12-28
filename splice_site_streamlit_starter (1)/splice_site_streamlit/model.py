"""Model definition and preprocessing for the splice-site CNN.

Architecture copied from the user's notebook cell defining SpliceResAttnCNN.
Input contract: batch of uppercase A/C/G/T sequences, exactly 600 bp each.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn as nn


CLASS_NAMES = {0: "No-splice", 1: "Acceptor", 2: "Donor"}
SEQUENCE_LENGTH = 600


def build_sinusoidal_pos_enc(seq_len: int, dim: int) -> torch.Tensor:
    position = torch.arange(seq_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, dtype=torch.float32)
        * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(seq_len, dim, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)


class DilatedResBlock1D(nn.Module):
    def __init__(
        self,
        channels: int = 144,
        kernel_size: int = 7,
        dilation: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        pad = dilation * (kernel_size - 1) // 2
        self.block = nn.Sequential(
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=pad,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels,
                channels,
                kernel_size=kernel_size,
                padding=pad,
                dilation=dilation,
                bias=False,
            ),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class SpliceResAttnCNN(nn.Module):
    """Multi-scale dilated residual 1D-CNN with learned attention pooling."""

    def __init__(
        self,
        in_channels: int = 4,
        branch_channels: int = 48,
        stem_kernels: tuple[int, ...] = (7, 11, 15),
        dilations: tuple[int, ...] = (1, 2, 4, 8),
        res_kernel_size: int = 7,
        res_dropout: float = 0.2,
        num_classes: int = 3,
    ) -> None:
        super().__init__()
        hidden_dim = branch_channels * len(stem_kernels)

        self.stem_branches = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels,
                    branch_channels,
                    kernel_size=k,
                    padding=k // 2,
                    bias=False,
                )
                for k in stem_kernels
            ]
        )
        self.stem_norm_act = nn.Sequential(
            nn.BatchNorm1d(hidden_dim), nn.GELU()
        )
        self.res_blocks = nn.Sequential(
            *[
                DilatedResBlock1D(
                    channels=hidden_dim,
                    kernel_size=res_kernel_size,
                    dilation=d,
                    dropout=res_dropout,
                )
                for d in dilations
            ]
        )
        self.register_buffer(
            "pos_enc", build_sinusoidal_pos_enc(SEQUENCE_LENGTH, hidden_dim)
        )
        self.pos_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_scorer = nn.Sequential(
            nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1)
        )
        embed_dim = hidden_dim * 2
        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(0.3),
            nn.Linear(embed_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = torch.cat([branch(x) for branch in self.stem_branches], dim=1)
        h = self.stem_norm_act(h)
        h = self.res_blocks(h)

        h_t = h.transpose(1, 2)
        h_pos = h_t + self.pos_proj(self.pos_enc[:, : h_t.size(1), :])
        attn_logits = self.attn_scorer(h_pos).squeeze(-1)
        attn_weights = torch.softmax(attn_logits, dim=-1)

        attn_pool = torch.bmm(attn_weights.unsqueeze(1), h_t).squeeze(1)
        max_pool = h.max(dim=-1).values
        embedding = torch.cat([attn_pool, max_pool], dim=-1)
        logits = self.classifier(embedding)
        return logits, attn_weights, embedding


def encode_dna_sequences(sequences: Sequence[str]) -> torch.Tensor:
    """Return float32 one-hot tensor with shape (N, 4, 600), matching the notebook."""
    if not sequences:
        raise ValueError("Provide at least one DNA sequence.")

    cleaned = [str(seq).upper() for seq in sequences]
    for index, seq in enumerate(cleaned, start=1):
        if len(seq) != SEQUENCE_LENGTH:
            raise ValueError(
                f"Sequence {index} has {len(seq)} bases; this model requires exactly "
                f"{SEQUENCE_LENGTH}."
            )
        invalid = sorted(set(seq) - set("ACGT"))
        if invalid:
            raise ValueError(
                f"Sequence {index} contains unsupported characters: {', '.join(invalid)}. "
                "Only A, C, G and T are accepted; ambiguous bases such as N are not supported."
            )

    raw = np.frombuffer("".join(cleaned).encode("ascii"), dtype=np.uint8)
    raw = raw.reshape(len(cleaned), SEQUENCE_LENGTH)

    # Preserve the exact channel order used in the notebook: A=0, C=1, G=2, T=3.
    lut = np.full(256, -1, dtype=np.int8)
    lut[ord("A")] = 0
    lut[ord("C")] = 1
    lut[ord("G")] = 2
    lut[ord("T")] = 3
    indices = lut[raw]

    one_hot = np.zeros((len(cleaned), 4, SEQUENCE_LENGTH), dtype=np.float32)
    rows = np.arange(len(cleaned))[:, None]
    positions = np.arange(SEQUENCE_LENGTH)[None, :]
    one_hot[rows, indices, positions] = 1.0
    return torch.from_numpy(one_hot)
