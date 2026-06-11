"""
Verification tests for the FlashKL algorithm.

Test 1: Forward decomposition   — CE = KL - teacher_entropy          [fp64]
Test 2: Gradient invariance     — grad(KL) == grad(CE)               [fp64]
Test 3: Analytical gradient     — dL/dI == p_hat - p_bar             [fp64]
Test 4: FlashKL forward         — matches naive, across tile sizes   [fp32]
Test 5: FlashKL backward        — matches autograd, across tile sizes[fp32]
"""

import torch

from naive import (
    teacher_distribution, indexer_logits,
    kl_loss, ce_loss, simplified_loss, teacher_entropy,
)
from flashkl_pytorch import flashkl_pytorch_forward, flashkl_pytorch_backward


# ---- configuration -------------------------------------------------------

L = 64
H = 4       # teacher heads
H_I = 2     # indexer heads
d = 32      # teacher head dim
d_I = 32    # indexer head dim

device = "cuda" if torch.cuda.is_available() else "cpu"


def make_inputs(requires_grad=False, dtype=torch.float64):
    torch.manual_seed(42)
    kw = dict(device=device, dtype=dtype)
    Q_tea = torch.randn(H, L, d, **kw)
    K_tea = torch.randn(H, L, d, **kw)
    Q_idx = torch.randn(H_I, L, d_I, **kw, requires_grad=requires_grad)
    K_idx = torch.randn(L, d_I, **kw, requires_grad=requires_grad)
    W = torch.randn(L, H_I, **kw, requires_grad=requires_grad)
    return Q_tea, K_tea, Q_idx, K_idx, W


# ---- Test 1-3: 验证 KL 公式的数学推导 (fp64) ----------------------------
# 1) KL = CE + entropy, simplified_loss == CE
# 2) grad(KL) == grad(CE)  (teacher entropy 是常数, 梯度相同)
# 3) dL/dI = softmax(I) - p_bar  (解析梯度 == autograd)

def test_forward_decomposition():
    """CE = KL - teacher_entropy, and simplified_loss == ce_loss."""
    Q_tea, K_tea, Q_idx, K_idx, W = make_inputs()
    p_bar, _ = teacher_distribution(Q_tea, K_tea)
    p_bar = p_bar.detach()
    I = indexer_logits(Q_idx, K_idx, W).detach()

    L_kl = kl_loss(p_bar, I)
    L_ce = ce_loss(p_bar, I)
    L_simp = simplified_loss(p_bar, I)
    H_tea = teacher_entropy(p_bar)

    err1 = (L_ce - (L_kl - H_tea)).abs().item()
    err2 = (L_simp - L_ce).abs().item()

    print(f"  KL       = {L_kl.item():.10f}")
    print(f"  CE       = {L_ce.item():.10f}")
    print(f"  L_simp     = {L_simp.item():.10f}")
    print(f"  entropy  = {H_tea.item():.10f}")
    print(f"  |CE - (KL - entropy)| = {err1:.2e}")
    print(f"  |L_simp - CE|           = {err2:.2e}")
    assert err1 < 1e-8, f"FAILED: {err1}"
    assert err2 < 1e-8, f"FAILED: {err2}"
    print("  PASSED\n")


def test_gradient_invariance():
    """grad(KL) == grad(CE) w.r.t. Q_idx, K_idx, W (teacher entropy is const)."""
    Q_tea, K_tea, Q_idx, K_idx, W = make_inputs(requires_grad=True)
    p_bar, _ = teacher_distribution(Q_tea, K_tea)
    p_bar = p_bar.detach()

    I_kl = indexer_logits(Q_idx, K_idx, W)
    kl_loss(p_bar, I_kl).backward()
    grads_kl = [p.grad.clone() for p in (Q_idx, K_idx, W)]

    Q2 = Q_idx.detach().clone().requires_grad_(True)
    K2 = K_idx.detach().clone().requires_grad_(True)
    W2 = W.detach().clone().requires_grad_(True)
    ce_loss(p_bar, indexer_logits(Q2, K2, W2)).backward()
    grads_ce = [p.grad.clone() for p in (Q2, K2, W2)]

    for name, g_kl, g_ce in zip(["dQ_idx", "dK_idx", "dW"], grads_kl, grads_ce):
        err = (g_kl - g_ce).abs().max().item()
        print(f"  {name:6s}  max|grad_KL - grad_CE| = {err:.2e}")
        assert err < 1e-10, f"FAILED for {name}"
    print("  PASSED\n")


def test_analytical_gradient():
    """dL/dI == p_hat - p_bar  (Eq. 8)."""
    Q_tea, K_tea, Q_idx, K_idx, W = make_inputs()
    p_bar, _ = teacher_distribution(Q_tea, K_tea)
    p_bar = p_bar.detach()
    I = indexer_logits(Q_idx, K_idx, W).detach().requires_grad_(True)

    simplified_loss(p_bar, I).backward()

    analytical_dI = torch.softmax(I.detach(), dim=-1) - p_bar
    err = (I.grad - analytical_dI).abs().max().item()
    print(f"  max|autograd - (p_hat - p_bar)| = {err:.2e}")
    assert err < 1e-10, f"FAILED"
    print("  PASSED\n")


# ---- Test 4-5: FlashKL tiled vs naive (fp32) -----------------------------

TOL = (5e-4, 5e-3)


def test_flashkl_pytorch_forward():
    """FlashKL forward matches naive simplified_loss, fp32."""
    Q_tea, K_tea, Q_idx, K_idx, W = make_inputs(dtype=torch.float32)
    p_bar, _ = teacher_distribution(Q_tea, K_tea)
    p_bar = p_bar.detach()
    ref_loss = simplified_loss(p_bar, indexer_logits(Q_idx, K_idx, W).detach())

    atol, rtol = TOL
    for B_k in [L, 32, 16]:
        fl, _ = flashkl_pytorch_forward(
            Q_tea, K_tea, Q_idx.detach(), K_idx.detach(), W.detach(), B_k,
        )
        torch.testing.assert_close(
            fl.unsqueeze(0), ref_loss.detach().unsqueeze(0),
            atol=atol * abs(ref_loss.item()), rtol=rtol,
        )
        print(f"  B_k={B_k:3d}  OK")
    print("  PASSED\n")


def test_flashkl_pytorch_backward():
    """FlashKL backward matches autograd (simplified_loss + KL), fp32."""
    Q_tea, K_tea, Q_idx, K_idx, W = make_inputs(requires_grad=True, dtype=torch.float32)
    p_bar, _ = teacher_distribution(Q_tea, K_tea)
    p_bar = p_bar.detach()

    # ref from simplified_loss
    simplified_loss(p_bar, indexer_logits(Q_idx, K_idx, W)).backward()
    ref_simp = [Q_idx.grad.clone(), K_idx.grad.clone(), W.grad.clone()]

    # ref from full KL (should be identical since teacher entropy is const)
    Q2 = Q_idx.detach().clone().requires_grad_(True)
    K2 = K_idx.detach().clone().requires_grad_(True)
    W2 = W.detach().clone().requires_grad_(True)
    kl_loss(p_bar, indexer_logits(Q2, K2, W2)).backward()
    ref_kl = [Q2.grad.clone(), K2.grad.clone(), W2.grad.clone()]

    atol, rtol = TOL
    data = (Q_idx.detach(), K_idx.detach(), W.detach())

    for B_k in [L, 32, 16]:
        _, stats = flashkl_pytorch_forward(Q_tea, K_tea, *data, B_k)
        grads = flashkl_pytorch_backward(Q_tea, K_tea, *data, stats, B_k)

        for got, ref in zip(grads, ref_simp):
            torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)
        for got, ref in zip(grads, ref_kl):
            torch.testing.assert_close(got, ref, atol=atol, rtol=rtol)

        print(f"  B_k={B_k:3d}  OK (vs simplified + vs KL)")
    print("  PASSED\n")


# ---- main -----------------------------------------------------------------

if __name__ == "__main__":
    sep = "=" * 64
    print(sep)
    print("FlashKL — Verification Suite")
    print(sep)
    print(f"L={L}  H={H}  H_I={H_I}  d={d}  d_I={d_I}")
    print(f"device={device}\n")

    print("Test 1: Forward decomposition (CE = KL - entropy) [fp64]")
    test_forward_decomposition()

    print("Test 2: Gradient invariance (KL vs CE) [fp64]")
    test_gradient_invariance()

    print("Test 3: Analytical gradient (dL/dI = p_hat - p_bar) [fp64]")
    test_analytical_gradient()

    print("Test 4: FlashKL forward matches naive [fp32]")
    test_flashkl_pytorch_forward()

    print("Test 5: FlashKL backward matches autograd [fp32]")
    test_flashkl_pytorch_backward()

    print(sep)
    print("All 5 tests passed.")
    print(sep)
