# FlashKL

> Like Flash Attention, but for KL loss — one-pass, $O(L)$ memory, no $L \times L$ materialization.

详细算法推导见 [FlashKL.md](https://zhuanlan.zhihu.com/p/2048512989352010720)

## 文件说明

| 文件 | 说明 |
|---|---|
| `FlashKL.md` | 算法推导、公式、伪代码 |
| `naive.py` | $O(L^2)$ 朴素实现（reference） |
| `flashkl_pytorch.py` | FlashKL one-pass tiled 实现（PyTorch） |
| `run_tests.py` | 正确性验证（数学推导 fp64 + 算法对比 fp32） |

## Quick Start

```bash
python run_tests.py
```

## TODO

- [ ] TileLang fused kernel 实现
- [ ] 显存和时间复杂度对比
- [ ] Teacher entropy 的 two-pass TileLang 实现
