"""Evidential Dirichlet heads — Module 4 of MCCF.

Implements the bias-free linear-plus-ReLU-plus-one construction that converts
a latent representation into a Dirichlet parameter vector
:math:`\\boldsymbol{\\alpha} \\in \\mathbb{R}^K_{>0}` (Sensoy et al., 2018;
Han et al., 2023).

Two classes are exposed:

``EvidentialHead``
    A single head: ``alpha = ReLU(W h) + 1`` (clamped at ``e_max``).
    The linear layer has no bias, so zero input produces vacuous evidence
    ``alpha = 1`` exactly.  An optional boolean ``present`` flag forces the
    output to ``ones(K)`` for absent samples, providing defence-in-depth on
    top of the upstream Module 3 zeroing invariant.

``MultiHeadEvidentialBank``
    Aggregates ``M + 1`` heads: one per modality plus one global head.  The
    per-modality heads consume the ``(B, M, d)`` post-fusion representation
    from Module 3 (with the presence mask applied as a per-sample gate);
    the global head consumes the ``(B, d)`` fused representation
    ungated.

Three lightweight utility functions — ``dirichlet_strength``, ``vacuity``,
``mean`` — are exposed at module level and also as ``staticmethod`` on both
classes.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------- utilities


def dirichlet_strength(alpha: torch.Tensor) -> torch.Tensor:
    """Return :math:`S = \\sum_k \\alpha_k`, shape ``(..., 1)``."""
    return alpha.sum(dim=-1, keepdim=True)


def vacuity(alpha: torch.Tensor, num_classes: Optional[int] = None) -> torch.Tensor:
    """Return :math:`u = K / S`, shape ``(..., 1)``."""
    K = num_classes if num_classes is not None else alpha.shape[-1]
    return float(K) / dirichlet_strength(alpha)


def mean(alpha: torch.Tensor) -> torch.Tensor:
    """Return the Dirichlet mean :math:`\\pi_k = \\alpha_k / S`, shape ``(..., K)``."""
    return alpha / dirichlet_strength(alpha)


# ------------------------------------------------------------- EvidentialHead


class EvidentialHead(nn.Module):
    """Single-source evidential output head.

    Parameters
    ----------
    embedding_dim
        Input feature dimension :math:`d`.
    num_classes
        Output dimension :math:`K` (Dirichlet parameter length).
    e_max
        Maximum value for the evidence vector before adding one.  Default
        50.0.  Clamping prevents numerical instability in downstream
        Dempster-Shafer combination (Module 5).  Pass ``None`` to disable.
    activation
        Either ``"relu"`` (default; Sensoy et al., 2018, Han et al., 2023)
        or ``"softplus"`` (a sometimes-recommended smoother alternative).
    """

    # Expose utilities as staticmethods per Section 4.2.
    dirichlet_strength = staticmethod(dirichlet_strength)
    vacuity = staticmethod(vacuity)
    mean = staticmethod(mean)

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        e_max: Optional[float] = 50.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if embedding_dim < 1 or num_classes < 1:
            raise ValueError("embedding_dim and num_classes must be positive")
        if activation not in {"relu", "softplus"}:
            raise ValueError(
                f"activation must be 'relu' or 'softplus'; got {activation!r}"
            )
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.e_max = e_max
        self.activation = activation
        # Bias-free linear so zero input -> zero pre-activation -> alpha = 1.
        self.linear = nn.Linear(embedding_dim, num_classes, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        present: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute the Dirichlet parameter :math:`\\boldsymbol{\\alpha}`.

        Parameters
        ----------
        h
            Tensor of shape ``(B, d)``.
        present
            Optional boolean tensor of shape ``(B,)``.  Rows where
            ``present[b] = False`` are forced to ``ones(K)`` (vacuous
            evidence) regardless of the linear-layer output.  When
            ``None``, no gating is applied.

        Returns
        -------
        ``alpha`` of shape ``(B, K)``, strictly positive.
        """
        if h.dim() != 2:
            raise ValueError(f"h must be (B, d); got shape {tuple(h.shape)}")
        if h.shape[1] != self.embedding_dim:
            raise ValueError(
                f"h has feature dim {h.shape[1]} but module configured for "
                f"embedding_dim={self.embedding_dim}"
            )
        pre = self.linear(h)
        if self.activation == "relu":
            evidence = F.relu(pre)
        else:
            evidence = F.softplus(pre)
        if self.e_max is not None:
            evidence = evidence.clamp(max=self.e_max)
        alpha = evidence + 1.0  # strictly positive by construction

        if present is not None:
            if present.dtype != torch.bool:
                present = present.bool()
            if present.shape != (h.shape[0],):
                raise ValueError(
                    f"present must be (B,)=({h.shape[0]},); got "
                    f"{tuple(present.shape)}"
                )
            ones = torch.ones_like(alpha)
            alpha = torch.where(present.unsqueeze(-1), alpha, ones)
        return alpha


# ---------------------------------------------------- MultiHeadEvidentialBank


class MultiHeadEvidentialBank(nn.Module):
    """Aggregate of :math:`M + 1` evidential heads: per-modality + global.

    Parameters
    ----------
    num_modalities
        Number of modality-specific heads :math:`M`.
    embedding_dim
        Shared input dimension :math:`d`.
    num_classes
        Output dimension :math:`K`.
    e_max
        Maximum evidence value (passed to each head).  Default 50.0.
    activation
        ``"relu"`` (default) or ``"softplus"``.

    Inputs to ``forward``
    ---------------------
    representations
        Dictionary with keys ``"per_modality"`` (shape ``(B, M, d)``) and
        ``"global"`` (shape ``(B, d)``).  This matches the output of
        Module 3's ``BottleneckTransformer``.
    presence_mask
        Boolean tensor of shape ``(B, M)``.

    Returns
    -------
    Dictionary with keys ``"per_modality_alpha"`` (shape ``(B, M, K)``) and
    ``"global_alpha"`` (shape ``(B, K)``).  Per-modality alphas for absent
    modalities are exactly ``ones(K)``.  The global alpha is always
    computed without gating.
    """

    # Expose utilities as staticmethods per Section 4.2.
    dirichlet_strength = staticmethod(dirichlet_strength)
    vacuity = staticmethod(vacuity)
    mean = staticmethod(mean)

    def __init__(
        self,
        num_modalities: int,
        embedding_dim: int,
        num_classes: int,
        e_max: Optional[float] = 50.0,
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if num_modalities < 1:
            raise ValueError("num_modalities must be at least 1")
        self.num_modalities = num_modalities
        self.embedding_dim = embedding_dim
        self.num_classes = num_classes
        self.e_max = e_max
        self.activation = activation

        self.modality_heads = nn.ModuleList(
            [
                EvidentialHead(
                    embedding_dim=embedding_dim,
                    num_classes=num_classes,
                    e_max=e_max,
                    activation=activation,
                )
                for _ in range(num_modalities)
            ]
        )
        self.global_head = EvidentialHead(
            embedding_dim=embedding_dim,
            num_classes=num_classes,
            e_max=e_max,
            activation=activation,
        )

    def forward(
        self,
        representations: Dict[str, torch.Tensor],
        presence_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        if not isinstance(representations, dict):
            raise TypeError(
                "representations must be a dict with keys 'per_modality' and 'global'"
            )
        for key in ("per_modality", "global"):
            if key not in representations:
                raise KeyError(f"representations is missing required key '{key}'")
        per_mod = representations["per_modality"]    # (B, M, d)
        glob = representations["global"]             # (B, d)

        if per_mod.dim() != 3:
            raise ValueError(
                f"per_modality must be (B, M, d); got shape {tuple(per_mod.shape)}"
            )
        B, M, D = per_mod.shape
        if M != self.num_modalities:
            raise ValueError(
                f"per_modality has M={M} but bank configured for "
                f"num_modalities={self.num_modalities}"
            )
        if D != self.embedding_dim:
            raise ValueError(
                f"per_modality has dim={D} but bank configured for "
                f"embedding_dim={self.embedding_dim}"
            )
        if glob.shape != (B, self.embedding_dim):
            raise ValueError(
                f"global must be (B, d)=({B}, {self.embedding_dim}); got "
                f"{tuple(glob.shape)}"
            )
        if presence_mask.shape != (B, M):
            raise ValueError(
                f"presence_mask must be (B, M)=({B}, {M}); got "
                f"{tuple(presence_mask.shape)}"
            )
        if presence_mask.dtype != torch.bool:
            presence_mask = presence_mask.bool()

        per_alphas = []
        for m, head in enumerate(self.modality_heads):
            alpha_m = head(per_mod[:, m, :], present=presence_mask[:, m])
            per_alphas.append(alpha_m)
        per_modality_alpha = torch.stack(per_alphas, dim=1)   # (B, M, K)

        # Global head is never gated by presence (Section 4.2).
        global_alpha = self.global_head(glob, present=None)   # (B, K)

        return {
            "per_modality_alpha": per_modality_alpha,
            "global_alpha": global_alpha,
        }
