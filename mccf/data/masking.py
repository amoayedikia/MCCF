"""Modality masking utilities for MCCF.

This module implements the two masking primitives that the rest of the
MCCF pipeline depends on:

* :func:`enumerate_subsets` -- deterministic enumeration of all
  ``2 ** M - 1`` non-empty binary modality-presence masks.  Used by the
  Mondrian conformal calibrator (Module 7) and by per-subset evaluation
  routines.

* :class:`MaskSampler` -- generator of training-time modality-dropout
  masks.  Supports two sampling modes: ``"bernoulli"`` (each modality
  independently dropped with probability ``p_mod``, all-zero rows
  rejected) and ``"stratified"`` (uniform over the ``2 ** M - 1``
  non-empty subsets, balanced per batch).  The stratified mode is used to
  produce calibration batches that contain adequate samples for every
  subset.

These utilities depend only on ``torch`` and the standard library, in
line with the Section 1.3 dependency policy in
``MCCF_Module_Specifications.md``.
"""

from __future__ import annotations

from typing import List, Literal, Optional, Union

import torch


# ---------------------------------------------------------------------------
# Subset enumeration
# ---------------------------------------------------------------------------


def enumerate_subsets(M: int) -> List[torch.Tensor]:
    """Return all ``2 ** M - 1`` non-empty binary masks of length ``M``.

    The ordering is deterministic and follows the integer representation
    of the mask, with bit 0 of the integer corresponding to position 0 of
    the mask (least-significant-bit-first).  Concretely, the mask at
    return index ``i`` (zero-based) is the binary expansion of ``i + 1``;
    integer 1 is ``[True, False, False, ...]``, integer 2 is
    ``[False, True, False, ...]``, integer 3 is
    ``[True, True, False, ...]``, and so on.

    Parameters
    ----------
    M : int
        Number of modalities.  Must be a positive integer.

    Returns
    -------
    list of torch.BoolTensor
        Length ``2 ** M - 1``.  Each tensor has shape ``(M,)`` and dtype
        ``torch.bool``.

    Raises
    ------
    ValueError
        If ``M`` is not a positive integer, or if ``M`` is large enough
        (more than 30) that the enumeration would be prohibitively large.
    """
    if not isinstance(M, int) or isinstance(M, bool) or M <= 0:
        raise ValueError(f"M must be a positive integer, got {M!r}.")
    if M > 30:
        raise ValueError(
            f"M = {M} would produce 2 ** {M} - 1 subsets, which is "
            "prohibitively large.  This utility is intended for small "
            "M (typically 2-6)."
        )

    subsets = []
    for integer in range(1, 1 << M):
        bits = [(integer >> j) & 1 for j in range(M)]
        subsets.append(torch.tensor(bits, dtype=torch.bool))
    return subsets


# ---------------------------------------------------------------------------
# Mask sampler
# ---------------------------------------------------------------------------


class MaskSampler:
    """Generator of training-time modality-presence masks.

    Parameters
    ----------
    M : int
        Number of modalities.  Must be a positive integer.
    p_mod : float
        Per-modality dropout probability, in ``[0, 1)``.  Each modality
        is independently dropped with probability ``p_mod`` in Bernoulli
        mode.  The bound excludes ``1.0`` because that would drop every
        modality and leave no signal.

    Notes
    -----
    The marginal probability of any one modality being present in
    ``"bernoulli"`` mode is *slightly higher* than ``1 - p_mod``.  The
    all-zero-row rejection step skews the post-rejection distribution
    toward subsets with more modalities present, by an amount that grows
    with ``p_mod``.  Downstream code should not assume strict
    independence of the entries of a sampled mask.
    """

    def __init__(self, M: int, p_mod: float) -> None:
        if not isinstance(M, int) or isinstance(M, bool) or M <= 0:
            raise ValueError(f"M must be a positive integer, got {M!r}.")
        if not 0.0 <= float(p_mod) < 1.0:
            raise ValueError(
                f"p_mod must lie in [0, 1), got {p_mod!r}.  "
                "p_mod = 1.0 would drop every modality."
            )
        self.M = int(M)
        self.p_mod = float(p_mod)
        self.p_present = 1.0 - self.p_mod

        # Cache the enumeration so we do not rebuild it on every call.
        self._subsets_cpu = torch.stack(enumerate_subsets(self.M), dim=0)

    # ----- public API ------------------------------------------------------

    def sample(
        self,
        batch_size: int,
        device: Optional[Union[torch.device, str]] = None,
        mode: Literal["bernoulli", "stratified"] = "bernoulli",
    ) -> torch.Tensor:
        """Draw a batch of modality-presence masks.

        Parameters
        ----------
        batch_size : int
            Number of masks to draw.  Must be positive.
        device : torch.device, str, or None
            Device on which to place the returned tensor.  Defaults to CPU.
        mode : {"bernoulli", "stratified"}
            Sampling mode.

        Returns
        -------
        torch.BoolTensor
            Shape ``(batch_size, M)``.  Every row has at least one
            ``True`` entry.

        Notes
        -----
        In stratified mode, the batch is balanced across the
        ``2 ** M - 1`` non-empty subsets: each subset appears exactly
        ``batch_size // (2 ** M - 1)`` times, plus at most one additional
        appearance from a uniformly random subset of size ``batch_size %
        (2 ** M - 1)``.  The order of the resulting batch is then
        permuted uniformly at random.
        """
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}.")
        device = torch.device("cpu") if device is None else torch.device(device)

        if mode == "bernoulli":
            return self._sample_bernoulli(batch_size, device)
        if mode == "stratified":
            return self._sample_stratified(batch_size, device)
        raise ValueError(f"mode must be 'bernoulli' or 'stratified', got {mode!r}.")

    # ----- internal helpers ------------------------------------------------

    def _sample_bernoulli(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Independent Bernoulli sampling with all-zero rejection.

        We sample the whole batch in one shot, identify all-zero rows,
        and resample only those rows in a small loop.  Each pass is a
        Bernoulli draw with the same parameter, so the loop terminates
        quickly in practice (geometric distribution over passes); we
        cap the number of passes to detect pathological ``p_mod`` close
        to ``1``.
        """
        probs = torch.full(
            (batch_size, self.M), self.p_present, device=device, dtype=torch.float32
        )
        masks = torch.bernoulli(probs).bool()

        all_zero = ~masks.any(dim=1)
        max_passes = 100
        for _ in range(max_passes):
            if not all_zero.any():
                return masks
            n_bad = int(all_zero.sum().item())
            replacement_probs = torch.full(
                (n_bad, self.M), self.p_present, device=device, dtype=torch.float32
            )
            replacement = torch.bernoulli(replacement_probs).bool()
            masks[all_zero] = replacement
            all_zero = ~masks.any(dim=1)
        raise RuntimeError(
            f"Bernoulli mask rejection failed to terminate after "
            f"{max_passes} passes.  This usually indicates p_mod is very "
            "close to 1.0; lower p_mod or switch to stratified mode."
        )

    def _sample_stratified(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Balanced enumeration of subsets, permuted randomly.

        For ``batch_size = k * (2 ** M - 1)`` the returned batch contains
        each non-empty subset exactly ``k`` times; this is what Mondrian
        calibration relies on for per-subset quantile estimation.  If
        ``batch_size`` is not divisible, the remainder is filled by a
        uniformly random selection of distinct subsets so that no subset
        is over-represented by more than one occurrence in the batch.
        """
        num_subsets = self._subsets_cpu.shape[0]
        base_count = batch_size // num_subsets
        remainder = batch_size - base_count * num_subsets

        index_chunks: List[torch.Tensor] = []
        if base_count > 0:
            base = torch.arange(num_subsets, device=device).repeat(base_count)
            index_chunks.append(base)
        if remainder > 0:
            extra = torch.randperm(num_subsets, device=device)[:remainder]
            index_chunks.append(extra)
        indices = torch.cat(index_chunks, dim=0)

        permutation = torch.randperm(indices.shape[0], device=device)
        indices = indices[permutation]

        subsets = self._subsets_cpu.to(device)
        return subsets[indices]
