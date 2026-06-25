"""Multimodal Bottleneck Transformer (MBT) Backbone — Module 3.

Implements the cross-modal fusion backbone of MCCF.  Each modality contributes
a single pooled token (``N_m = 1``) plus a learned identity token added as a
position-like signal.  A small set of learnable bottleneck tokens mediates
cross-modal information flow from layer ``fusion_start_layer`` onward.

Structural invariants (Section 3.4 of the specification):

* Stream isolation for layers :math:`\\ell < L_f`.  Each modality token only
  attends to itself.
* Bottleneck-mediated cross-attention for layers :math:`\\ell \\geq L_f`.
  Modality tokens attend to themselves and to the bottleneck only; bottleneck
  tokens attend to themselves and to all present modality tokens.
* Absent modalities (``presence_mask[b, m] = False``) are masked out of all
  attention to and from their token, and the per-modality output is forced to
  exactly zero post-hoc.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .transformer import TransformerBlock


class BottleneckTransformer(nn.Module):
    """Multimodal Bottleneck Transformer backbone.

    Parameters
    ----------
    num_modalities
        Number of modalities :math:`M`.
    embedding_dim
        Shared embedding dimension :math:`d`.
    num_layers
        Total number of Transformer layers :math:`L`.  Default 12.
    fusion_start_layer
        1-indexed layer at which bottleneck-mediated cross-attention begins
        (:math:`L_f`).  Layers ``1..L_f-1`` are stream-isolated.  Default 8.
    num_bottleneck_tokens
        Number of bottleneck tokens :math:`B`.  Default 4.
    num_heads
        Number of attention heads.  Default 8.
    mlp_ratio
        MLP expansion ratio in each Transformer block.  Default 4.0.
    dropout
        Dropout probability inside each block.  Default 0.1.
    """

    def __init__(
        self,
        num_modalities: int,
        embedding_dim: int,
        num_layers: int = 12,
        fusion_start_layer: int = 8,
        num_bottleneck_tokens: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")
        if not (1 <= fusion_start_layer <= num_layers + 1):
            raise ValueError(
                f"fusion_start_layer must be in [1, num_layers+1], got "
                f"{fusion_start_layer} for num_layers={num_layers}"
            )
        if num_bottleneck_tokens < 1:
            raise ValueError("num_bottleneck_tokens must be at least 1")

        self.num_modalities = num_modalities
        self.embedding_dim = embedding_dim
        self.num_layers = num_layers
        # 0-indexed cut-off: layers with index >= fusion_start_idx are fused.
        self.fusion_start_layer = fusion_start_layer
        self._fusion_start_idx = fusion_start_layer - 1
        self.num_bottleneck_tokens = num_bottleneck_tokens
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        self.dropout = dropout

        # Learned identity tokens (Section 3.4 — Modality-identity tokens).
        # Shape (M, d).  Exposed publicly as per the specification.
        self.modality_identity_tokens = nn.Parameter(
            torch.empty(num_modalities, embedding_dim)
        )
        nn.init.normal_(self.modality_identity_tokens, std=0.02)

        # Learned bottleneck tokens.  Shape (B, d).
        self.bottleneck_tokens = nn.Parameter(
            torch.empty(num_bottleneck_tokens, embedding_dim)
        )
        nn.init.normal_(self.bottleneck_tokens, std=0.02)

        # Final layer norm for the bottleneck stream (used for the global
        # representation) and the modality stream (used for per-modality
        # outputs).  Standard practice in pre-norm Transformers.
        self.norm_global = nn.LayerNorm(embedding_dim)
        self.norm_per_modality = nn.LayerNorm(embedding_dim)

        # Transformer blocks.  We keep one block per layer, regardless of
        # early/late status; the difference between early and late layers is
        # the attention mask, not the parameter count.
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(
                    embedding_dim=embedding_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    # ------------------------------------------------------------------ utils

    def _build_allow_mask(
        self,
        presence_mask: torch.Tensor,
        is_fusion_layer: bool,
    ) -> torch.Tensor:
        """Build the per-sample (B, T, T) boolean allow mask for a layer.

        ``T`` is ``M`` for stream-isolated layers and ``M + n_bot`` for
        fusion layers.  In the latter, positions ``0..M-1`` are modality
        tokens and positions ``M..M+n_bot-1`` are bottleneck tokens.
        """
        B, M = presence_mask.shape
        device = presence_mask.device
        if not is_fusion_layer:
            # Stream isolation with N_m = 1: each token attends only to itself.
            # Encode this as the identity mask.
            allow = torch.eye(M, dtype=torch.bool, device=device)
            allow = allow.unsqueeze(0).expand(B, M, M).clone()
            # Absent modalities can still self-attend (we will zero the
            # output post-hoc); this avoids all-False rows.
            return allow

        n_bot = self.num_bottleneck_tokens
        T = M + n_bot

        # Structural block-mask, shape (T, T):
        #   M-block: identity (modality i to modality i only)
        #   M x n_bot block: True (modality attends to bottleneck)
        #   n_bot x M block: True (bottleneck attends to modality)
        #   n_bot x n_bot block: True (bottleneck self-attends)
        base = torch.zeros((T, T), dtype=torch.bool, device=device)
        idx = torch.arange(M, device=device)
        base[idx, idx] = True            # modality self
        base[:M, M:] = True              # modality -> bottleneck
        base[M:, :M] = True              # bottleneck -> modality
        base[M:, M:] = True              # bottleneck self

        # Per-sample presence: bottleneck tokens are always present.
        bot_pres = torch.ones((B, n_bot), dtype=torch.bool, device=device)
        full_pres = torch.cat([presence_mask, bot_pres], dim=1)  # (B, T)

        # Disallow attention TO absent keys (column j absent => no one
        # attends to j).  Keep rows for absent queries permissive on the
        # diagonal so the softmax does not produce NaN; the corresponding
        # outputs will be zeroed downstream.
        allow = base.unsqueeze(0) & full_pres.unsqueeze(1)  # (B, T, T)
        eye = torch.eye(T, dtype=torch.bool, device=device).unsqueeze(0)
        allow = allow | eye  # ensure diagonal is True for numerical safety
        return allow

    # --------------------------------------------------------------- forward

    def forward(
        self,
        embeddings: torch.Tensor,
        presence_mask: torch.Tensor,
        return_layer_outputs: bool = False,
        return_attn_weights: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Forward pass.

        Parameters
        ----------
        embeddings
            Per-modality embeddings, shape ``(B, M, d)`` (from Module 2).
        presence_mask
            Boolean tensor of shape ``(B, M)``.  ``True`` indicates the
            modality is present for that sample.
        return_layer_outputs
            If True, also return a list of per-layer (modality, bottleneck)
            tensors under the keys ``"layer_modality"`` and
            ``"layer_bottleneck"``.  Used by validation tests 3 and 4.
        return_attn_weights
            If True, also return per-layer attention weights of shape
            ``(B, H, T, T)`` under the key ``"attn_weights"``.  Used by
            validation tests 5 and 6.

        Returns
        -------
        Dictionary with the following keys:

        ``"global"``
            Fused global representation, shape ``(B, d)``.  Computed as the
            mean of post-fusion bottleneck tokens.
        ``"per_modality"``
            Post-fusion per-modality representations, shape ``(B, M, d)``,
            with absent modalities exactly zero.
        ``"layer_modality"`` (optional)
            List of length ``L`` of tensors of shape ``(B, M, d)`` giving
            the modality stream representations after each layer.
        ``"layer_bottleneck"`` (optional)
            List of length ``L`` of tensors of shape ``(B, n_bot, d)``
            giving the bottleneck stream representations after each layer.
            Entries for stream-isolated layers (before fusion starts) are
            the initial bottleneck embeddings broadcast over the batch (the
            bottleneck has not yet entered the computation).
        ``"attn_weights"`` (optional)
            List of length ``L``.  For stream-isolated layers, entries
            have shape ``(B, H, M, M)``.  For fusion layers, entries have
            shape ``(B, H, M + n_bot, M + n_bot)``.
        """
        if embeddings.dim() != 3:
            raise ValueError(
                f"embeddings must be (B, M, d); got shape {tuple(embeddings.shape)}"
            )
        B, M, D = embeddings.shape
        if M != self.num_modalities:
            raise ValueError(
                f"embeddings has M={M} modalities but module was configured "
                f"with num_modalities={self.num_modalities}"
            )
        if D != self.embedding_dim:
            raise ValueError(
                f"embeddings has dim={D} but module was configured with "
                f"embedding_dim={self.embedding_dim}"
            )
        if presence_mask.shape != (B, M):
            raise ValueError(
                f"presence_mask must be (B, M)=({B}, {M}); got "
                f"{tuple(presence_mask.shape)}"
            )
        if presence_mask.dtype != torch.bool:
            presence_mask = presence_mask.bool()

        device = embeddings.device
        pres_f = presence_mask.to(embeddings.dtype).unsqueeze(-1)  # (B, M, 1)

        # Add identity tokens, then gate by presence so absent modalities
        # contribute exactly zero through both the identity and the embedding
        # (Section 3.4: $\mathbf{h}^{(m)} \leftarrow \mathbf{h}^{(m)} \cdot s_m$).
        mod_tokens = embeddings + self.modality_identity_tokens.unsqueeze(0)
        mod_tokens = mod_tokens * pres_f  # (B, M, d)

        # Pre-compute the two allow masks (they depend only on presence).
        allow_iso = self._build_allow_mask(presence_mask, is_fusion_layer=False)
        allow_fuse = self._build_allow_mask(presence_mask, is_fusion_layer=True)

        # Bottleneck tokens are introduced when we enter the fusion regime.
        bot_tokens: Optional[torch.Tensor] = None  # set lazily

        layer_modality_outs: List[torch.Tensor] = []
        layer_bottleneck_outs: List[torch.Tensor] = []
        attn_weights_per_layer: List[torch.Tensor] = []

        # The initial bottleneck broadcast (used for "layer_bottleneck" log
        # entries before the fusion regime starts, where the bottleneck has
        # not yet been involved).
        init_bot = self.bottleneck_tokens.unsqueeze(0).expand(B, -1, -1)

        for layer_idx, block in enumerate(self.blocks):
            in_fusion = layer_idx >= self._fusion_start_idx

            if in_fusion:
                # Initialise the bottleneck stream on entry to fusion.
                if bot_tokens is None:
                    bot_tokens = self.bottleneck_tokens.unsqueeze(0).expand(
                        B, -1, -1
                    ).contiguous()
                # Concatenate modality and bottleneck streams.
                x = torch.cat([mod_tokens, bot_tokens], dim=1)
                x, attn = block(
                    x, allow_mask=allow_fuse, return_attn=return_attn_weights
                )
                mod_tokens = x[:, :M, :]
                bot_tokens = x[:, M:, :]
                # Re-zero absent modalities to keep the invariant exact across
                # layers (LayerNorm + residual could otherwise drift them
                # toward small non-zero values from the bias-free LN means).
                mod_tokens = mod_tokens * pres_f
            else:
                # Stream-isolated regime: modality tokens only.
                mod_tokens, attn = block(
                    mod_tokens,
                    allow_mask=allow_iso,
                    return_attn=return_attn_weights,
                )
                mod_tokens = mod_tokens * pres_f

            if return_layer_outputs:
                layer_modality_outs.append(mod_tokens)
                layer_bottleneck_outs.append(
                    bot_tokens if bot_tokens is not None else init_bot
                )
            if return_attn_weights:
                attn_weights_per_layer.append(attn)

        # Final norms.  bot_tokens is guaranteed to be set because the spec
        # requires fusion_start_layer <= num_layers (otherwise the model has
        # no fusion regime, which we permit only for unit-test convenience).
        if bot_tokens is None:
            bot_tokens = self.bottleneck_tokens.unsqueeze(0).expand(B, -1, -1)

        bot_normed = self.norm_global(bot_tokens)            # (B, n_bot, d)
        mod_normed = self.norm_per_modality(mod_tokens)      # (B, M, d)
        # Re-apply presence gating after LayerNorm (LN with affine bias can
        # turn zeros into non-zero values).
        mod_normed = mod_normed * pres_f

        global_rep = bot_normed.mean(dim=1)                  # (B, d)

        out: Dict[str, torch.Tensor] = {
            "global": global_rep,
            "per_modality": mod_normed,
        }
        if return_layer_outputs:
            out["layer_modality"] = layer_modality_outs
            out["layer_bottleneck"] = layer_bottleneck_outs
        if return_attn_weights:
            out["attn_weights"] = attn_weights_per_layer
        return out
