"""
FlashKL: one-pass tiled forward and backward for DSA warmup KL loss.

Memory complexity: O(L * H) instead of O(L^2).
"""

import math
import torch
import torch.nn.functional as F


def flashkl_pytorch_forward(
    Q_tea: torch.Tensor,   # [H, L, d]
    K_tea: torch.Tensor,   # [H, L, d]
    Q_idx: torch.Tensor,   # [H_I, L, d_I]
    K_idx: torch.Tensor,   # [L, d_I]
    W: torch.Tensor,       # [L, H_I]
    B_k: int,
):
    """
    One-pass tiled forward.

    Returns:
        loss:  scalar (acc_dtype)
        stats: dict   saved for backward (acc_dtype)
    """
    H, L, d = Q_tea.shape
    dev, dt = Q_tea.device, Q_tea.dtype
    acc_dt = torch.float32 if dt.itemsize < 4 else dt

    M = torch.full((H, L), float("-inf"), device=dev, dtype=acc_dt)
    D = torch.zeros(H, L, device=dev, dtype=acc_dt)
    N = torch.zeros(H, L, device=dev, dtype=acc_dt)
    m = torch.full((L,), float("-inf"), device=dev, dtype=acc_dt)
    ell = torch.zeros(L, device=dev, dtype=acc_dt)

    for j in range(math.ceil(L / B_k)):
        s0, s1 = j * B_k, min((j + 1) * B_k, L)
        Kt = K_tea[:, s0:s1]                                        # [H, B, d]
        Ki = K_idx[s0:s1]                                            # [B, d_I]

        # indexer logits — matmul in input dtype
        z = torch.einsum('hld, sd -> hls', Q_idx, Ki)                # [H_I, L, B]
        I_tile = torch.einsum('lh, hls -> ls', W, F.relu(z))        # [L, B]

        # promote for accumulation
        I_acc = I_tile.to(acc_dt)

        # indexer online softmax 
        m_blk = I_acc.max(dim=1).values
        m_new = torch.max(m, m_blk)
        ell = ell * torch.exp(m - m_new) + torch.exp(I_acc - m_new.unsqueeze(1)).sum(1)
        m = m_new

        # teacher online softmax 
        alpha = torch.einsum('hld, hsd -> hls', Q_tea, Kt).to(acc_dt) / math.sqrt(d)

        M_blk = alpha.max(dim=2).values
        M_new = torch.max(M, M_blk)
        rho = torch.exp(M - M_new)
        e = torch.exp(alpha - M_new.unsqueeze(2))
        D = D * rho + e.sum(2)
        N = N * rho + torch.einsum('hls, ls -> hl', e, I_acc)
        M = M_new

    loss = (-(N / D).sum(0) / H + m + torch.log(ell)).sum()
    return loss, {"M": M, "D": D, "m": m, "ell": ell}


def flashkl_pytorch_backward(
    Q_tea: torch.Tensor,   # [H, L, d]
    K_tea: torch.Tensor,   # [H, L, d]
    Q_idx: torch.Tensor,   # [H_I, L, d_I]
    K_idx: torch.Tensor,   # [L, d_I]
    W: torch.Tensor,       # [L, H_I]
    stats: dict,
    B_k: int,
):
    """
    Tiled backward with recomputation

    Returns:
        dQ_idx: [H_I, L, d_I]
        dK_idx: [L, d_I]
        dW:     [L, H_I]
    """
    H, L, d = Q_tea.shape
    dt = Q_tea.dtype
    acc_dt = torch.float32 if dt.itemsize < 4 else dt

    M, D = stats["M"], stats["D"]
    m_saved, ell_saved = stats["m"], stats["ell"]

    dQ_idx = torch.zeros_like(Q_idx, dtype=acc_dt)
    dK_idx = torch.zeros_like(K_idx, dtype=acc_dt)
    dW = torch.zeros_like(W, dtype=acc_dt)

    for j in range(math.ceil(L / B_k)):
        s0, s1 = j * B_k, min((j + 1) * B_k, L)
        Kt = K_tea[:, s0:s1]
        Ki = K_idx[s0:s1]

        # recompute indexer logits — matmul in input dtype
        z = torch.einsum('hld, sd -> hls', Q_idx, Ki)                # [H_I, L, B]
        relu_z = F.relu(z)
        I_tile = torch.einsum('lh, hls -> ls', W, relu_z)           # [L, B]

        # recover p_hat, p_bar in acc_dtype
        I_acc = I_tile.to(acc_dt)
        p_hat = torch.exp(I_acc - m_saved.unsqueeze(1)) / ell_saved.unsqueeze(1)

        alpha = torch.einsum('hld, hsd -> hls', Q_tea, Kt).to(acc_dt) / math.sqrt(d)
        p_bar = (torch.exp(alpha - M.unsqueeze(2)) / D.unsqueeze(2)).mean(0)

        # dL/dI = p_hat - p_bar 
        g = p_hat - p_bar                                             # [L, B]

        # parameter gradients , vectorized over heads
        mask = (z > 0).to(acc_dt)                                     # [H_I, L, B]
        W_acc = W.to(acc_dt)
        # g_tilde[h, l, s] = g[l, s] * W[l, h] * mask[h, l, s]
        g_tilde = g.unsqueeze(0) * W_acc.T.unsqueeze(-1) * mask      # [H_I, L, B]

        Ki_acc = Ki.to(acc_dt)
        Q_acc = Q_idx.to(acc_dt)
        relu_acc = relu_z.to(acc_dt)

        dQ_idx += torch.einsum('hls, sd -> hld', g_tilde, Ki_acc)
        dK_idx[s0:s1] += torch.einsum('hls, hld -> sd', g_tilde, Q_acc)
        dW += torch.einsum('ls, hls -> lh', g, relu_acc)

    return dQ_idx, dK_idx, dW
