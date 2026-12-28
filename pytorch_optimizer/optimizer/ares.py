import math

import torch

from pytorch_optimizer.base.exception import NoComplexParameterError, NoSparseGradientError
from pytorch_optimizer.base.optimizer import BaseOptimizer
from pytorch_optimizer.base.type import Betas, Closure, Defaults, Loss, ParamGroup, ParamsT


@torch.no_grad()
def randomized_block_power_iteration(
    matrix: torch.Tensor,
    rank: int,
    oversample: int = 10,
    num_power_iterations: int = 20,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Estimate the leading singular subspace with Halko-style randomized block power iteration.

    Args:
        matrix: Matrix whose singular subspace to estimate.
        rank: Target rank. The sketch draws `rank + oversample` columns.
        oversample: Number of extra sketch columns for a better subspace estimate.
        num_power_iterations: Number of power iterations, re-orthonormalizing in float32 for stability.
        generator: Random number generator for the sketch. `None` uses the global stream.

    Returns:
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Approximate singular factors, in float32.

    """
    matrix = matrix.to(torch.float32)

    omega = torch.randn(
        matrix.shape[1], rank + oversample, generator=generator, dtype=torch.float32, device=matrix.device
    )

    y = matrix @ omega
    for _ in range(num_power_iterations):
        y, _ = torch.linalg.qr(y)
        y = matrix.T @ y
        y, _ = torch.linalg.qr(y)
        y = matrix @ y

    q, _ = torch.linalg.qr(y)

    u_base, s, v_base_t = torch.linalg.svd(q.T @ matrix, full_matrices=False)

    return q @ u_base, s, v_base_t


class Ares(BaseOptimizer):
    """Adaptive-rank optimizer that fits each update rank to the observed gradient spectrum.

    Implements Ares from "Spectral-Driven Adaptive-Rank Optimizer for Large Language Model Reinforcement
    Learning with Verifiable Rewards" (arXiv:2610.16533). Reference implementation:
    https://github.com/RUCAIBox/Ares

    Each 2D gradient is factorized with randomized block power iteration. The entropy of the resulting
    spectrum gives an effective rank that is smoothed across steps with bias correction, the gradient is
    truncated to that rank, and a bias-corrected AdamW step with decoupled weight decay runs on the
    truncated gradient, scaled by `scale`. Parameters with fewer than two dimensions take a standard
    AdamW step without the `scale` factor.

    Args:
        params: Parameters to optimize or dictionaries defining parameter groups.
        lr: Learning rate.
        betas: Decay rates for the first and second moments.
        eps: Term added to the denominator to improve numerical stability.
        weight_decay: Weight decay coefficient.
        scale: Extra factor scaling the low-rank update of 2D parameters.
        init_rank: Rank budget of the truncated update.
        rank_ema_coef: Decay rate of the rank moving average. `0.0` disables smoothing.
        generator: Random number generator for the sketch. `None` uses the global stream.

    """

    def __init__(
        self,
        params: ParamsT,
        lr: float = 1e-2,
        betas: Betas = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        scale: float = 1.0,
        init_rank: int = 32,
        rank_ema_coef: float = 0.0,
        generator: torch.Generator | None = None,
        **kwargs,
    ):
        self.validate_learning_rate(lr)
        self.validate_betas(betas)
        self.validate_non_negative(eps, 'eps')
        self.validate_non_negative(weight_decay, 'weight_decay')
        self.validate_positive(init_rank, 'init_rank')
        self.validate_range(rank_ema_coef, 'rank_ema_coef', 0.0, 1.0)

        self.generator = generator

        defaults: Defaults = {
            'lr': lr,
            'betas': betas,
            'eps': eps,
            'weight_decay': weight_decay,
            'scale': scale,
            'init_rank': init_rank,
            'rank_ema_coef': rank_ema_coef,
        }

        super().__init__(params, defaults)

    def __str__(self) -> str:
        return 'Ares'

    @staticmethod
    def get_effective_rank(singular_values: torch.Tensor, init_rank: int) -> torch.Tensor:
        """Estimate the effective rank from the gradient spectrum entropy, clipped to `[1, init_rank]`."""
        energy = singular_values.square()
        probabilities = energy / energy.sum().clamp_min_(torch.finfo(torch.float32).eps)

        entropy = -(probabilities * (probabilities + 1e-12).log()).sum()

        return entropy.exp().clamp_(1.0, float(init_rank))

    def init_group(self, group: ParamGroup, **kwargs) -> None:
        if 'step' not in group:
            group['step'] = 0

        for p in group['params']:
            if p.grad is None:
                continue

            grad = p.grad
            if grad.is_sparse:
                raise NoSparseGradientError(str(self))

            if torch.is_complex(p):
                raise NoComplexParameterError(str(self))

            state = self.state[p]
            if len(state) == 0:
                state['momentum_buffer'] = torch.zeros_like(grad)
                state['square_avg'] = torch.zeros_like(grad)
                state['rank'] = group['init_rank']

    @torch.no_grad()
    def step(self, closure: Closure = None) -> Loss:
        loss: Loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            self.init_group(group)
            group['step'] += 1

            beta1, beta2 = group['betas']
            step: int = group['step']

            bias_correction1: float = self.debias(beta1, step)
            bias_correction2_sqrt: float = math.sqrt(self.debias(beta2, step))
            step_size: float = group['lr'] / bias_correction1

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                state = self.state[p]

                update = grad
                scale: float = 1.0
                if p.ndim >= 2:
                    u, s, v_t = randomized_block_power_iteration(grad, group['init_rank'], generator=self.generator)

                    r_hat = self.get_effective_rank(s, group['init_rank'])
                    rank_ema_coef: float = group['rank_ema_coef']
                    rank_bound: float = min(group['init_rank'], s.numel())

                    # EMA smoothing with bias correction; the prior is the tracked rank,
                    # initialized to init_rank — matching the reference implementation exactly
                    # (at step 1 with c > 0 this yields a full-rank first update, as in Ares.py)
                    smoothed_rank = (
                        rank_ema_coef * state['rank'] + (1.0 - rank_ema_coef) * r_hat
                    ) / (1.0 - rank_ema_coef**step)

                    rank: int = int(smoothed_rank.clamp(1.0, rank_bound))
                    state['rank'] = rank

                    update = ((u[:, :rank] * s[:rank]) @ v_t[:rank]).to(grad.dtype)
                    scale = group['scale']

                self.apply_weight_decay(
                    p,
                    grad=None,
                    lr=group['lr'],
                    weight_decay=group['weight_decay'],
                    weight_decouple=True,
                    fixed_decay=False,
                )

                momentum_buffer, square_avg = state['momentum_buffer'], state['square_avg']

                momentum_buffer.lerp_(update, weight=1.0 - beta1)
                square_avg.mul_(beta2).addcmul_(update, update, value=1.0 - beta2)

                de_nom = square_avg.sqrt().div_(bias_correction2_sqrt).add_(group['eps'])

                p.addcdiv_(momentum_buffer, de_nom, value=-step_size * scale)

        return loss
