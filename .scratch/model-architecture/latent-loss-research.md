# Latent prediction loss: primary implementation evidence

Research scope: Scene/Trace auxiliary training, not a ready-made AutoSpire recipe. Read CONTEXT.md, domain instructions and ADR 0001. No implementation or ADR changed.

## Findings

**SPR is the closest conceptual match for action-conditioned future latent prediction.** Its official `spr_loss` L2-normalizes prediction and target (`eps=1e-3`), computes squared error summed over features, then averages views. This equals a scaled cosine-distance objective, not LayerNorm plus Huber. The global path includes a projector and online-only final predictor; target encoder/projector are copied and gradient-disabled. Its momentum update includes the target projector as well as encoder. There is no VICReg variance term in this path. [Official model implementation](https://github.com/mila-iqia/spr/blob/release/src/models.py#L268-L341).

SPR combines this with distributional Q-learning, masks predictions after termination, and applies prioritized replay importance weights to both RL and auxiliary terms. Those weights correct sampling and are not labels saying losing actions are bad. [Official loss aggregation](https://github.com/mila-iqia/spr/blob/release/src/algos.py#L243-L294). This is evidence for an auxiliary objective alongside RL, not a demonstrated pure behavior-cloning recipe on full games.

An important reproduction detail: the official README distinguishes augmentation and no-augmentation commands. It recommends momentum-tau 1 for augmented SPR, versus 0.01 and dropout 0.5 without augmentation. These are update-rate arguments, not automatically the target-retention coefficient used in our earlier EMA notation. Do not copy a generic 0.99 and call it the published recipe. [Official run instructions](https://github.com/mila-iqia/spr#usage).

**V-JEPA supplies a precise Transformer/EMA implementation, but a different task.** `forward_target` applies feature-wise LayerNorm to targets under no-grad. The predictor output is compared directly to that target: mean absolute error raised to `loss_exp`, divided by that exponent. It does not apply the proposed extra loss-time LayerNorm to both sides. EMA occurs after the optimizer update, with target retention `m` and online coefficient `1-m`. [Official training loop](https://github.com/facebookresearch/jepa/blob/main/app/vjepa/train.py#L387-L450).

The published ViT-L configuration uses `loss_exp: 1.0` (L1), `reg_coeff: 0.0`, EMA from 0.998 to 1.0, warmup 40 epochs, gradient clipping 10, and batch 24 per process across 16×8 processes. The implementation has an optional predictor-patch variance penalty, but it is disabled in this configuration. This is not evidence that an across-scene variance penalty is necessary or that the same hyperparameters suit a 24 GB machine. [Official configuration](https://github.com/facebookresearch/jepa/blob/main/configs/pretrain/vitl16.yaml).

**VICReg is the reference for an explicit variance term, not for the proposed whole mixture.** It uses two augmented views, a shared encoder/projector, MSE invariance, standard-deviation floors, and off-diagonal covariance penalties. Statistics are computed after distributed batch gathering; standard deviation is `sqrt(var + 1e-4)` with floor 1. Both branches train. There is no EMA target in this forward. [Official implementation](https://github.com/facebookresearch/vicreg/blob/main/main_vicreg.py#L176-L199).

## Implications for AutoSpire (inference, not published results)

- Our current **BC + EMA + latent prediction + variance** combination is a custom synthesis. The prior dual-LayerNorm/Huber suggestion is not the above reference implementation. Do not present it as mature/proven.
- ADR 0001 currently commits to explicit variance regularization. Following SPR or the V-JEPA published recipe exactly would revise that decision; do not silently remove it. Alternatively retain it as an explicitly experimental modification, with evidence and diagnostics.
- Full-trajectory processing is compatible with sampled transition losses, but hundreds of adjacent scenes are not equivalent to hundreds of independent episodes for variance statistics. Gradient accumulation of microbatch losses does not reproduce variance/covariance over the concatenated batch.
- With K learned summary slots, pooling all slots into the statistical sample axis can satisfy variance through slot identity even if scene content is constant. Compute per-slot across-scene statistics or explicitly audit content sensitivity; do not mistake slot diversity for scene diversity.
- A std floor 1 on unit-L2 vectors is dimensionally inconsistent: coordinate scales are about 1/sqrt(d). SPR's L2-normalized prediction loss and VICReg's std threshold cannot be pasted together unchanged on the same normalized tensor.
- Deterministic future regression in a partially observed stochastic game can learn averages/medians over possible futures. Low loss does not establish useful dynamics or decision quality.
- Before attributing previous convergence trouble to architecture, require small-data memorization for all action modes, valid-mask/target-index checks, then activate auxiliary training in the same implementation and monitor per-loss gradient norms and held-out action metrics. This is staged debugging, not two architecture development tracks.

## Recommendation for the design discussion

Use SPR as the conceptual reference for action-conditioned latent prediction and V-JEPA as the exact Transformer target-normalization/EMA reference, but choose one coherent executable loss recipe before implementation. First acknowledge that explicit variance is a project-specific addition. Avoid freezing coefficients before checking their scales, statistical sample axis and actual gradients on representative batches. No source inspected establishes convergence of the full proposed Scene/Trace system on mixed-quality complete game trajectories.
