# master_eq

One folder per task. Each holds an `analyze.ipynb`, one detailed notebook per
experiment (`<experiment>.ipynb`: train to 99% of the edge, then the third-order
expansion) and, in `scouts/`, its scout (`scout_<experiment>.ipynb`: a learning-rate
sweep showing loss spikes and the top two eigenvalues against 2/lr). Networks are
named presets in `eos_decay.architectures` (`{"arch": ..., "preset": ...}`).
Notebooks run from their own folder and save next to themselves: detailed runs in
`<task>/runs/<experiment>_lr<lr>/` (each folder's `runs/last_run.txt` is what its
`analyze.ipynb` opens by default), scouts in `<task>/scouts/runs/<experiment>/lr<lr>_steps<steps>/`.

| task | experiment | network (preset) | data | loss | lr (detailed) | scout lrs |
|---|---|---|---|---|---|---|
| chebyshev | `mlp_tanh` | MLP 50, init x0.3 (`mlp/chebyshev_tanh`) | chebyshev-3-20 | MSE | 0.05 | 0.05, 0.075, 0.1 |
| chebyshev | `mlp_gelu` | MLP 50, init x0.3 (`mlp/chebyshev_gelu`) | chebyshev-3-20 | MSE | 0.05 | 0.05, 0.075, 0.1 |
| cifar10 | `mlp_gelu_mse` | MLP 200-200, GELU (`mlp/cifar_gelu`) | 4-class 1000 | MSE | 2/200 | 2/200, 2/400 |
| cifar10 | `mlp_tanh_mse` | MLP 200-200, tanh (`mlp/cifar_tanh`) | 4-class 1000 | MSE | 2/200 | 2/200, 2/400 |
| cifar10 | `cnn_mse` | CNN 32-32, GELU (`cnn/cifar`) | 4-class 1000 | MSE | 2/400 | 2/200, 2/400 |
| cifar10 | `cnn_ce` | CNN 32-32, GELU (`cnn/cifar`) | cats vs dogs 5000 | ce | 2/200* | 2/100, 2/200, 2/400 |
| cifar10 | `vit_mse` | SimpleViT, depth 2, dim 64, 2 heads (`vit/cifar_small`) | cats vs dogs 5000 | binary MSE | 2/200* | 2/100, 2/200, 2/400 |
| cifar10 | `vit_ce` | SimpleViT, depth 2, dim 64, 2 heads (`vit/cifar_small`) | cats vs dogs 5000 | ce | 2/200* | 2/100, 2/200, 2/400 |
| sorting | `lstm` | LSTM 64 (`lstm/sorting`) | sort 6 digits of 3 | `LOSS`: MSE or CE | 0.1* | 0.2, 0.1, 0.05 |
| sorting | `transformer` | minGPT, 2 layers, dim 64, 2 heads (`transformer/sorting`) | sort 6 digits of 3 | `LOSS`: MSE or CE | 2/400 (MSE), 2/150 (CE)* | MSE 2/300, 2/400, 2/600; CE 2/100, 2/150, 2/200 |

\* placeholder until the matching scout has been run.

Data
- chebyshev-3-20: 20 points.
- 4-class 1000: the first 250 CIFAR-10 training images of each of classes 0-3, standardized
  with the subset's own per-channel statistics; one-hot targets.
- cats vs dogs 5000: Damian et al.'s binary task, the first 2500 cats (class 3, label -1) and
  2500 dogs (class 5, label +1), standardized the same way; one output. Binary MSE is
  `F.mse_loss` on that output, ce is `log(1 + exp(-y f))` (EOS-main's `binary_mse` and
  `ce`).
- sorting: minGPT's task, all 729 sequences of 6 digits in {0, 1, 2}, each followed by its
  sorted copy; the model reads the 11-token concatenation minus its last token and predicts
  the 6 sorted tokens causally. Set `LOSS = "mse"` (one-hot targets) or `"ce"` at the top of
  the notebook; runs are named `<model>_<loss>`.

Every detailed notebook uses the same Phase B settings: schemes `master_eq`, `no_along_u`,
`null_space_gradS`, `const_coeffs`, `master_eq_no_rot_eignablaS`; 1-3 projections (tol 1e-3);
precision float64 for the initial projection, the stored state and the GD / reference
gradients, float32 for HVPs, eigensolves and grad S. The new notebooks expose `stop_gap`
(Damian et al. stop at lambda_2 >= 1.9/lr; None by default).
