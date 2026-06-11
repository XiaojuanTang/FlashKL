"""
Naive O(L^2) reference implementation for DSA warmup loss.

Materializes full L x L attention / indexer matrices.
Used solely for correctness verification against the tiled algorithm.
"""

import math
import torch
import torch.nn.functional as F


def teacher_distribution(Q_tea: torch.Tensor, K_tea: torch.Tensor):
    """
    Per-head softmax attention, then average across heads.

    Args:
        Q_tea: [H, L, d]
        K_tea: [H, L, d]
    Returns:
        p_bar: [L, L]  averaged teacher distribution
        A:     [H, L, L]  per-head attention weights
    """
    d = Q_tea.shape[-1]
    alpha = torch.bmm(Q_tea, K_tea.transpose(1, 2)) / math.sqrt(d)
    A = F.softmax(alpha, dim=-1)
    p_bar = A.mean(dim=0)
    return p_bar, A


def indexer_logits(Q_idx: torch.Tensor, K_idx: torch.Tensor, W: torch.Tensor):
    """
    Multi-head ReLU-gated indexer:
        I_{t,s} = sum_j  w_{t,j} * ReLU( q^{I,(j)}_t^T  k^I_s )

    Args:
        Q_idx: [H_I, L, d_I]
        K_idx: [L, d_I]       (shared across indexer heads)
        W:     [L, H_I]       per-position head weights
    Returns:
        I: [L, L]
    """
    z = Q_idx @ K_idx.T                                  # [H_I, L, L]
    return torch.einsum('th, hts -> ts', W, F.relu(z))   # [L, L]


# ---- loss variants --------------------------------------------------------

def kl_loss(p_bar: torch.Tensor, I: torch.Tensor):
    """Full KL(p_bar || softmax(I)), summed over all query positions."""
    return F.kl_div(F.log_softmax(I, dim=-1), p_bar, reduction='sum')


def ce_loss(p_bar: torch.Tensor, I: torch.Tensor):
    """Cross-entropy  H(p_bar, softmax(I))  =  -sum p_bar * log softmax(I)."""
    return -(p_bar * F.log_softmax(I, dim=-1)).sum()


def simplified_loss(p_bar: torch.Tensor, I: torch.Tensor):
    """
    -sum_t (p_bar_t . I_t) + sum_t LSE(I_t).
    Algebraically identical to ce_loss.
    """
    return -(p_bar * I).sum() + torch.logsumexp(I, dim=-1).sum()


def teacher_entropy(p_bar: torch.Tensor):
    """sum p_bar * log(p_bar)  (negative of Shannon entropy)."""
    return torch.xlogy(p_bar, p_bar).sum()
