"""Exact greedy ties use public command ranks without perturbing scores."""

from collections.abc import Sequence

import torch
from torch import Tensor

from game.action_structure import GREEDY_TIE_BREAK_VERSION as GREEDY_TIE_BREAK_VERSION


def greedy_argmax(logits: Tensor, ranks: Sequence[Sequence[int]]) -> Tensor:
    """Return original candidate indices, ranking only exactly maximal logits.

    Ranks are dense, CPU-owned priorities for each row's legal candidates.
    Padding receives a larger rank and cannot defeat a legal tied candidate.
    Read original logits rather than normalized probabilities: normalization may
    round distinct logits to equal log probabilities.
    """
    width = logits.shape[-1]
    priorities = torch.tensor([list(row) + [width] * (width - len(row)) for row in ranks],
                              dtype=torch.long, device='cpu').to(logits.device)
    maxima = logits.amax(-1, keepdim=True)
    ties = logits.eq(maxima)
    selected = priorities.masked_fill(~ties, width + 1).argmin(-1)
    # Preserve torch.argmax's existing behavior for nonfinite rows without a max.
    return torch.where(ties.any(-1), selected, logits.argmax(-1))
