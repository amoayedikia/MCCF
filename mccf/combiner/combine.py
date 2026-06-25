"""Dempster-Shafer combination rule for Dirichlet evidence.

Implements Module 5 of the MCCF specification.

Formula
-------
This implementation uses the standard Dempster combination rule for Dirichlet
evidence as formulated by Han et al. (2021/2023, Trusted Multi-View
Classification):

    α_k^(a⊕b) = (α_k^a - 1)(α_k^b - 1) / K  +  α_k^a + α_k^b - 1

which can be derived by transforming to belief/uncertainty masses
(b_k = (α_k - 1)/S, u = K/S), applying Dempster's rule there, and
transforming back. This form is mathematically equivalent to the rule
written in subjective-logic notation and is the form that makes the
vacuous-as-neutral-element property explicit:

    α^a ⊕ 1 = α^a    (because (α^a - 1)·0/K + α^a + 1 - 1 = α^a)

NOTE ON SPEC DISCREPANCY
------------------------
The literal formula written in §5.2 of MCCF_Module_Specifications.md and
Eq. (4) of paper1-v2.tex,

    α_k^(a⊕b) = α_k^a·α_k^b/S^b + α_k^a·(S^b - K)/S^b + α_k^b·(S^a - K)/S^a,

does NOT satisfy the vacuous-as-neutral property (numerical check: for
α^a = (3, 1, 1) and α^b = 1, that formula yields (1.40, 0.73, 0.73) rather
than (3, 1, 1)). The validation tests in §5.6 (Tests 1, 2, 5, 6, 10) and
the §5.4 invariants require the vacuous-as-neutral property, so the formula
written in §5.2 / Eq. (4) appears to be a transcription error. The
implementation here matches the *behaviour* specified in §5.4 and tested
in §5.6, which is the standard TMC rule above. The paper's Eq. (4) and
the spec's formula display should both be corrected to the form used here.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn


def combine_two(alpha_a: Tensor, alpha_b: Tensor) -> Tensor:
    """Binary Dempster-Shafer combination of two Dirichlet parameter tensors.

    Parameters
    ----------
    alpha_a, alpha_b : Tensor
        Dirichlet concentration parameters of shape ``(..., K)``. Each entry
        must be strictly positive; in the MCCF pipeline they are produced
        by Module 4 with the constraint α_k ≥ 1.

    Returns
    -------
    Tensor
        Combined Dirichlet parameters of shape ``(..., K)``.

    Notes
    -----
    The combination rule is

        α_k^(a⊕b) = (α_k^a - 1)(α_k^b - 1) / K + α_k^a + α_k^b - 1.

    Key algebraic properties (verified by the Module 5 validation tests):

    * Vacuous-as-neutral: ``combine_two(1, α) == combine_two(α, 1) == α``.
    * Commutativity: ``combine_two(α, β) == combine_two(β, α)``.
    * Associativity: ``combine_two(combine_two(α, β), γ) ==
      combine_two(α, combine_two(β, γ))``.

    The function is a pure tensor operation: it has no learnable
    parameters, no module state, and no detach calls, so gradients flow
    cleanly to both inputs.
    """
    if alpha_a.shape != alpha_b.shape:
        raise ValueError(
            f"combine_two requires identical shapes; got "
            f"{tuple(alpha_a.shape)} and {tuple(alpha_b.shape)}."
        )
    if alpha_a.shape[-1] < 1:
        raise ValueError(
            f"Last dimension (number of classes K) must be at least 1; "
            f"got shape {tuple(alpha_a.shape)}."
        )

    k = alpha_a.shape[-1]
    # α_k^(a⊕b) = (α_k^a - 1)(α_k^b - 1) / K + α_k^a + α_k^b - 1
    # The (·-1)(·-1)/K term is the only one that can grow superlinearly;
    # all other terms are linear in the inputs.
    return (alpha_a - 1.0) * (alpha_b - 1.0) / k + alpha_a + alpha_b - 1.0


class DempsterShaferCombiner(nn.Module):
    """Iterative Dempster-Shafer combiner for per-modality and global evidence.

    Combines the M per-modality Dirichlet parameters and the single global
    Dirichlet parameter into one fused Dirichlet, following
    ``α = ⊕_m α^(m) ⊕ α^(global)``.

    The presence mask is part of the public signature for documentation and
    interface consistency, but is not used programmatically inside the
    combination: by the Module 4 invariant, the alpha vector for any absent
    modality already equals **1**, and the combination rule guarantees that
    this acts as the neutral element. Skipping absent modalities by mask
    would yield identical numerical results but would require a Python loop
    with control flow that varies per sample, defeating batched execution.

    The module is parameter-free and stateless; it inherits from ``nn.Module``
    purely to be composable with ``nn.Sequential``-style containers and to
    move with ``.to(device)``.
    """

    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        per_modality_alpha: Tensor,
        global_alpha: Tensor,
        presence_mask: Tensor,  # noqa: ARG002 — documented but unused; see docstring
    ) -> Tensor:
        """Combine per-modality and global Dirichlet parameters.

        Parameters
        ----------
        per_modality_alpha : Tensor
            Shape ``(B, M, K)``. The Dirichlet parameters from each of M
            modality-specific evidential heads. For absent modalities,
            entries must equal 1 (upstream invariant from Module 4).
        global_alpha : Tensor
            Shape ``(B, K)``. The Dirichlet parameters from the global
            evidential head operating on the fused MBT representation.
        presence_mask : Tensor
            Shape ``(B, M)``, dtype ``torch.bool``. Documented for interface
            consistency with the rest of the pipeline; not used in the
            combination logic (see class docstring).

        Returns
        -------
        Tensor
            Combined Dirichlet parameters of shape ``(B, K)``.
        """
        if per_modality_alpha.dim() != 3:
            raise ValueError(
                f"per_modality_alpha must be 3-D (B, M, K); got shape "
                f"{tuple(per_modality_alpha.shape)}."
            )
        if global_alpha.dim() != 2:
            raise ValueError(
                f"global_alpha must be 2-D (B, K); got shape "
                f"{tuple(global_alpha.shape)}."
            )
        b, m, k = per_modality_alpha.shape
        if global_alpha.shape != (b, k):
            raise ValueError(
                f"global_alpha shape {tuple(global_alpha.shape)} does not "
                f"match (B={b}, K={k}) from per_modality_alpha."
            )

        # Sequential combination. We start from the global alpha and fold in
        # the per-modality alphas one by one. Combination is associative and
        # commutative for orthogonal evidence sources, so the order does not
        # affect the result up to floating-point precision.
        combined = global_alpha
        for m_idx in range(m):
            combined = combine_two(combined, per_modality_alpha[:, m_idx, :])
        return combined

    def extra_repr(self) -> str:  # pragma: no cover — cosmetic
        return "stateless, parameter-free"
