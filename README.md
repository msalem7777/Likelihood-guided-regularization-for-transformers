# Likelihood-Guided Regularization in Attention-Based Models

A PyTorch implementation of **likelihood-guided variational Ising regularization** for Vision Transformers (ViTs), accompanying the paper *Likelihood-guided Regularization in Attention-Based Models* by Mohamed Salem and Inyoung Kim.

Unlike fixed-probability dropout and DropConnect, the proposed method learns a posterior retention probability for each regularized connection using predictive likelihood information and a backward structured Ising field. It represents uncertainty in both continuous weights and network connectivity, and induces probabilistic sparsity. The manuscript studies from-scratch training in data-limited regimes on MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100, with comparisons against Bayesian Dropout, Bayesian DropConnect and Sparse Variational Dropout.

<p align="center">
  <img src="https://raw.githubusercontent.com/msalem7777/Likelihood-guided-regularization-for-transformers/8bf708c76a5978173e4d03129669103f56ea0790/figs/LBRT.png" width="850" alt="Schematic of backward likelihood-guided Ising mask updates alongside weight backpropagation" />
</p>

*Illustration of backward mask propagation alongside weight optimization. The diagram is schematic; the equations below specify the revised prior and objective, and the built-in ViT uses mean pooling of patch representations.*

## Quick start

Install the dependencies in a Python environment with a compatible PyTorch and torchvision installation:

```bash
pip install -r requirements.txt
python examples/train_vit.py --dataset mnist --depth 4 --train-samples 300 --pilot-epochs 1 --ising-epochs 2 --output ~/lgr_example
```

The example downloads the dataset if necessary, selects a GPU when available, trains one model and saves both the validation-selected and final-epoch inference checkpoints. It restores the validation-selected checkpoint for test evaluation. Use a new output directory for each fit. The example is a short demonstration, not a manuscript experiment.

For all architecture and training options:

```bash
python examples/train_vit.py --help
```

| Option | Meaning |
| --- | --- |
| `--depth` | Number of transformer encoder blocks (any nonnegative integer, subject to memory). |
| `--embed-dim`, `--num-heads`, `--patch-size` | Embedding width, attention heads and image patch size. |
| `--train-samples` | Number of training observations; validation and held-out test partitions are disjoint. |
| `--pilot-epochs`, `--ising-epochs` | Warm-start and likelihood-guided training durations. |
| `--delta` | Baseline **drop** probability, not a fixed realized sparsity level. |
| `--posterior-log-std` | Log standard deviation of the variational Gaussian components (default `-4`). |
| `--mc-samples` | Number of paired mask draws used to estimate the final-layer likelihood contrast. |
| `--seed`, `--device`, `--data-root`, `--output` | Random seed, compute device, dataset location and local output directory. |

## Method

The notation and theoretical formulation below follow Sections 2–4 of the revised manuscript. Let $\mathbf W$ denote the continuous network weights, $\mathbf M$ their variational means, and $\boldsymbol\xi$ the binary connection-selection variables. For an individual weight $w_{j',j}$, define

$$
\xi_{j',j}=1\ \text{(retained)},\qquad \xi_{j',j}=0\ \text{(dropped)},\qquad
\pi_{j',j}=q(\xi_{j',j}=1).
$$

The corresponding drop probability is $1-\pi_{j',j}$. Code variables named `custom_mask_prob` and `avg_dropout_mask` store **drop** probabilities.

### 1. Gaussian weight prior and conditional variational posterior

The weight prior is an independent, zero-centered Gaussian prior (Eq. 1), with a separate backward Ising prior over connection-selection variables:

$$
p(\mathbf W)=\prod_{j,j'}\mathcal N(w_{j',j};0,\sigma_{\mathrm{prior}}^2).
$$

The spike-and-slab construction is in the **conditional variational posterior** (Eq. 12), not a two-variance Gaussian mixture prior:

$$
q_{\mathbf M}(w_{j',j}\mid\xi_{j',j})
=\xi_{j',j}\mathcal N(w_{j',j};m_{j',j},\sigma_q^2)
+(1-\xi_{j',j})\mathcal N(w_{j',j};0,\sigma_q^2).
$$

The retained and dropped components share the same posterior variance; they differ in their means. In particular, a dropped connection is assigned to a zero-centered Gaussian during stochastic Ising training, rather than physically removed.

The prior and posterior scales are distinct. The manuscript uses $\log\sigma_q=-4$ for the principal experiments and a fixed prior scale (Eq. 9):

$$
\sigma_{\mathrm{prior}}^2=\frac{1}{N_0\lambda_0},\qquad N_0=300,\quad \lambda_0=10^{-6}.
$$

Thus $\sigma_{\mathrm{prior}}\approx57.735$. The posterior sampling scale controls stochastic dispersion, while the prior scale controls Gaussian KL shrinkage of the variational means.

### 2. Backward Ising prior and structural sign

Use the centered drop state (Eqs. 2–3)

$$
d^{(l)}_{j',j}=1-\xi^{(l)}_{j',j},\qquad
z^{(l)}_{j',j}=2d^{(l)}_{j',j}-1=1-2\xi^{(l)}_{j',j}.
$$

Here $z=+1$ denotes dropping and $z=-1$ denotes retention. For a connection feeding node $j'$, the interaction with a downstream connection into node $j''$ is weighted by its squared weight (Eq. 4):

$$
\omega^{(l+1)}_{j'',j'}=
\frac{(w^{(l+1)}_{j'',j'})^2}{\sum_u(w^{(l+1)}_{j'',u})^2}.
$$

The denominator sums over the inputs of the downstream node $j''$ (**incoming normalization**). The backward conditional prior (Eqs. 5–6) is

$$
p(z^{(l)}_{j',j}\mid\mathbf z^{(l+1)},\mathbf W^{(l+1)})
=\frac{\exp\left\{z^{(l)}_{j',j}\left[h_\delta-\sum_{j''}\omega^{(l+1)}_{j'',j'}z^{(l+1)}_{j'',j'}\right]\right\}}
{2\cosh\left(h_\delta-\sum_{j''}\omega^{(l+1)}_{j'',j'}z^{(l+1)}_{j'',j'}\right)},
\qquad h_\delta=\tfrac12\log\frac{\delta}{1-\delta}.
$$

The structured prior factors backward from the final-layer Bernoulli prior (Eq. 8):

$$
p(\boldsymbol\xi\mid\mathbf W)=p(\boldsymbol\xi^{(L)})\prod_{l=1}^{L-1}
p(\boldsymbol\xi^{(l)}\mid\boldsymbol\xi^{(l+1)},\mathbf W^{(l+1)}).
$$

Replacing downstream states by their posterior expectations gives the structural contribution to retention log-odds (Eq. 19):

$$
S^{(l)}_{j',j}=2\sum_{j''}\omega^{(l+1)}_{j'',j'}\left(1-2\pi^{(l+1)}_{j'',j'}\right).
$$

**The manuscript formulation is counteracting:** a downstream drop probability above one half contributes positively to upstream retention log-odds; a downstream retention probability above one half contributes negatively. This is the structural contribution alone, not a guarantee about the complete posterior update.

| `ising_structural_arm` | Structural field |
| --- | --- |
| `counteracting` (manuscript) | $+S$ |
| `reinforcing` | $-S$ |
| `independent` | $0$ |

The optional reinforcing and independent settings alter only the structural field. The ordinary user-facing training example selects the counteracting formulation and incoming normalization.

### 3. Joint Q/K/V normalization

Query, key and value are parallel projections of the same representation, not three successive layers. Their squared-weight contributions are pooled using one shared denominator (Eqs. 22–23):

$$
\widetilde\omega^{(r,l+1)}_{j'',j'}=
\frac{(w^{(r,l+1)}_{j'',j'})^2}
{\sum_{t\in\{Q,K,V\}}\sum_u(w^{(t,l+1)}_{j'',u})^2},
\quad r\in\{Q,K,V\},
$$

$$
S^{(l)}_{j',j}=2\sum_{r\in\{Q,K,V\}}\sum_{j''}
\widetilde\omega^{(r,l+1)}_{j'',j'}\left(1-2\pi^{(r,l+1)}_{j'',j'}\right).
$$

The attention output projection is treated as an ordinary single-matrix layer. The interaction is defined over the full attention projections, not separately over individual heads. In code, an epsilon stabilizes the denominators and model-declared groups determine the backward traversal.

### 4. Variational objective and likelihood-guided update

The joint variational posterior factorizes as (Eq. 10)

$$
q_{\mathbf M,\boldsymbol\pi}(\mathbf W,\boldsymbol\xi)=
q_{\boldsymbol\pi}(\boldsymbol\xi)q_{\mathbf M}(\mathbf W\mid\boldsymbol\xi).
$$

The negative evidence lower bound (ELBO; Eq. 11) is

$$
\begin{aligned}
\mathcal J(\mathbf M,\boldsymbol\pi)={}&-\mathbb E_q\left[\log p(\mathbf y\mid\mathbf X,\mathbf W,\boldsymbol\xi)\right]\\
&+\mathbb E_{q(\boldsymbol\xi)}\left[\mathrm{KL}\left(q_{\mathbf M}(\mathbf W\mid\boldsymbol\xi)\,\Vert\,p(\mathbf W)\right)\right]\\
&+\mathbb E_q\left[\log q_{\boldsymbol\pi}(\boldsymbol\xi)-\log p(\boldsymbol\xi\mid\mathbf W)\right].
\end{aligned}
$$

The practical alternating algorithm holds the structural prior fixed during continuous weight updates and uses a local backward conditional field during mask updates. For one connection, the retained-minus-dropped Gaussian KL difference is (Eq. 16)

$$
\Delta K_{j',j}=K^+_{j',j}-K^-_{j',j}=\frac{m_{j',j}^2}{2\sigma_{\mathrm{prior}}^2}.
$$

For minibatch $\mathcal B$ of size $B$ and training-set size $N$, the mean-dependent continuous weight objective is (Eq. 18)

$$
\widehat{\mathcal J}_{\mathbf M}=
-\frac{1}{B}\sum_{n\in\mathcal B}\log p(y_n\mid\mathbf X_n,\widehat{\mathbf W},\widehat{\boldsymbol\xi})
+\frac{1}{N}\sum_{j,j'}\pi_{j',j}\frac{m_{j',j}^2}{2\sigma_{\mathrm{prior}}^2}.
$$

The Ising implementation includes this Gaussian KL term explicitly, rather than using Adam weight decay as a substitute for it.

Let $\Delta L=L^+-L^-$ denote the retained-minus-dropped expected log-likelihood contrast on the full-data scale. Expressing Eqs. 20–21 on the per-observation scale used for the direct final-layer calculation gives the local retention update

$$
\operatorname{logit}(\pi_{j',j}^{(l)})=
\log\frac{1-\delta}{\delta}+S_{j',j}^{(l)}+
\frac{\Delta L_{j',j}}{N}-\frac{m_{j',j}^2}{2N\sigma_{\mathrm{prior}}^2}.
$$

The full-data average likelihood contrast is estimated by its minibatch counterpart. At the final classification layer, $S=0$; the implementation estimates the contrast for each of the $C\times D$ connections using paired Monte Carlo draws of the other masks and shared Gaussian weight perturbations, including the fitted bias. Its returned probability is the **drop** probability, with the opposite logit sign. The feature-grouped final-layer option is retained as an alternative to the manuscript's full connection-level calculation.

### 5. Saliency approximation and alternating optimization

For preceding layers, direct retained-versus-dropped likelihood evaluation for each connection is expensive. The method uses an Optimal Brain Damage / Levenberg–Marquardt (LM)-motivated saliency approximation. The diagonal second-order deletion approximation at a local extremum is

$$
\Delta\mathcal L\approx\tfrac12 H_{aa}(\Delta w_a)^2,
$$

where $H_{aa}$ is the diagonal curvature of the loss with respect to weight $w_a$. The LM-style recursion for activation curvature omits the remainder term $R_j$ (Eqs. 32–33):

$$
c_j=[f'(a_j)]^2\sum_i w_{ij}^2c_i+R_j,
\qquad
\widetilde c_j=[f'(a_j)]^2\sum_i w_{ij}^2\widetilde c_i.
$$

The practical implementation uses gradient-derived saliency quantities rather than evaluating the exact Hessian. Specifically, its preceding-layer update combines the baseline retention log-odds, the signed structural contribution, and the propagated saliency score; it does not separately evaluate a paired likelihood contrast and subtract an explicit coordinate Gaussian KL difference at every preceding layer. The Gaussian KL remains explicit in the continuous weight objective. This distinction is important: the local theoretical sigmoid update is not a claim that every practical mask update is an exact coordinate minimizer of the full joint ELBO. See Property 5 for the separate sources of curvature-approximation error.

Available saliency modes are `LM_saliency_scores` (principal method), `diag_saliency_scores` (explicit diagonal-Hessian computational reference), and `no_saliency_scores` (structural-only ablation). The LM implementation avoids explicit Hessian evaluation but has additional computational cost, particularly in the final-layer calculation; it is not free. The manuscript establishes well-posedness of the local backward sweep under fixed quantities, not global convergence of the entire fitting algorithm.

Training proceeds through a warm-start with all regularized connections retained, followed by alternating mask and stochastic continuous-weight updates. An additional fine-tuning phase is configurable; it was not used in the principal manuscript experiments. The principal Ising protocol uses one warm-start epoch and 70 Ising epochs.

### 6. Checkpoints, predictive uncertainty and sparsity

For the manuscript reproduction protocol, training runs for its predetermined budget. The eligible checkpoint minimizing unpenalized validation cross-entropy is selected (Ising warm-start checkpoints are excluded), and the final-epoch state is also retained. At each checkpoint the prediction mask is the mean of up to 100 recent minibatch drop-probability matrices. Test observations are not used for fitting or checkpoint selection.

In the theoretical posterior predictive distribution (Eq. 24), average class probabilities over draws from $q(\boldsymbol\xi)q(\mathbf W\mid\boldsymbol\xi)$:

$$
\widehat p(\mathbf y^*\mid\mathbf X^*)=\frac{1}{T}\sum_{t=1}^{T}
f_{\mathbf W^{(t)},\boldsymbol\xi^{(t)}}(\mathbf X^*).
$$

The archived evaluation routine `predict_mc_posterior_weight_sampling_quantiles` implements Monte Carlo prediction with sampled Bernoulli masks multiplying Gaussian weight samples (zeroing sampled dropped weights at inference); deterministic prediction uses the retention-weighted variational means. This is distinct from the zero-centered Gaussian component used in stochastic Ising training. The manuscript reports modal class predictions and mean class probabilities for calibration in the principal experiments; warm-start accuracy is deterministic.

For $P$ regularized weights with saved averaged retention probabilities $\bar\pi_j$, posterior expected sparsity is

$$
\mathbb E[N_{\mathrm{dropped}}]=\sum_{j=1}^{P}(1-\bar\pi_j),\qquad
\text{Expected dropped percentage}=\frac{100}{P}\sum_{j=1}^{P}(1-\bar\pi_j).
$$

Use `utils.ising_structure.expected_mask_sparsity(model)` after restoring a checkpoint for this quantity. It is not the number of weights exceeding a drop threshold. The dense weight matrices remain in place; physical pruning and corresponding inference speedups are not established by posterior sparsity alone.

## Architecture and custom models

The built-in ViT supports configurable depth. It consists of a patch projection, pre-normalized self-attention and feed-forward encoder blocks with residual connections, mean pooling over patches, and a two-layer classification head. The manuscript used two encoder blocks, but the current implementation is not restricted to that depth.

The trainer accepts a compatible custom model through `VisionTransformerTrainer(args, model=my_model)`. The model supplies `ising_groups()`, returning the actual `BBBLinear` objects in forward structural order: singleton groups for serial projections, and tuples for parallel projections of equal shape. For example, a model with a projection, parallel Q/K/V maps, an output projection and a classifier can declare:

```python
def ising_groups(self):
    return (
        (self.input_projection,),
        (self.value, self.key, self.query),
        (self.attention_output,),
        (self.classifier,),
    )
```

These are illustrative attribute names for the custom model, not required names. All registered Bayesian linear layers must occur exactly once, adjacent group widths must be compatible, and the last group must be a single classifier. The final member of a parallel group supplies the representative for the existing LM recursion; all members contribute to its pooled structural field. The trainer works with module objects rather than hard-coded layer paths or parameter registration order. The declaration represents a grouped-chain approximation, not automatic inference of an arbitrary computational graph or a general residual-path curvature algorithm. The current dual-checkpoint implementation supports one non-DataParallel model.

## Reproduction and tests

The exact manuscript source is preserved at tag [`neural-networks-revision2-20261214`](https://github.com/msalem7777/Likelihood-guided-regularization-for-transformers/tree/neural-networks-revision2-20261214) (commit `508345e`). Use that tag for manuscript reproduction; use the default branch for the configurable trainer.

The frozen `examples/p3_final_rerun.py` driver provides `--preflight`, `--run` and `--summarize` for the fixed experiment grid. Its `--help` lists the arguments. Select `--arms counteracting` when constructing the manuscript campaign. The paper's main two-block configurations and method-specific training budgets are distinct from the quick-start example. No experimental results, checkpoints or downloaded datasets are needed to use the code.

Quick synthetic software checks on the current branch:

```bash
python tests/smoke_ising_modules.py
python tests/smoke_p3_final.py --device cpu
```

## Repository layout

| File or directory | Purpose |
| --- | --- |
| `examples/train_vit.py` | Standalone configurable ViT training example. |
| `main/VisionTransformer_Trainer.py` | Likelihood contrast, saliency, mask updates, weight optimization and prediction. |
| `transformer_layers/bbb_linear.py` | Conditional Gaussian stochastic linear layer. |
| `transformer_layers/bbb_ViT.py` | ViT and architecture-owned connectivity declaration. |
| `utils/ising_traversal.py` | Validated, module-based traversal and pooled structural field. |
| `utils/ising_structure.py` | Structural sign and expected sparsity. |
| `utils/dual_checkpoint.py` | Validation-selected and final-epoch inference states. |
| `data_loader/` | Seeded train/validation/test partitioning. |
| `examples/p3_final_rerun.py` | Fixed manuscript experiment driver. |
| `tests/` | Synthetic smoke tests and numerical checks. |

## Citing

```bibtex
@article{salem_kim_ising_vit,
  title   = {Likelihood-guided Regularization in Attention-Based Models},
  author  = {Salem, Mohamed and Kim, Inyoung},
  note    = {Department of Statistics, Virginia Tech}
}
```

## Acknowledgements

We thank the authors of Crossformer, Informer, Autoformer, Pyraformer and FEDformer for their open-source code utilities.
