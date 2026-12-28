import math

import pytest
import torch

from pytorch_optimizer.base.exception import NegativeLRError
from pytorch_optimizer.optimizer import load_optimizer
from tests.fixtures import make_parameter
from tests.utils import build_optimizer


def reference_randomized_block_power_iteration(matrix, k, oversample=10, num_power_iterations=20, generator=None):
    """Reference RBPI (https://github.com/RUCAIBox/Ares, file `Ares.py`), transcribed from the pinned brief math."""
    matrix = matrix.to(torch.float32)
    omega = torch.randn(
        matrix.shape[1], k + oversample, generator=generator, dtype=torch.float32, device=matrix.device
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


@torch.no_grad()
def reference_ares_step(params, state, group, generator=None):
    """Reference per-step update (https://github.com/RUCAIBox/Ares, `Ares.py`), transcribed from the pinned brief math.

    RBPI + entropy-based effective rank + bias-corrected rank EMA + AdamW step on the truncated gradient.
    """
    beta1, beta2 = group['betas']

    for p in params:
        grad = p.grad
        st = state[p]
        st['step'] += 1
        step = st['step']

        p.mul_(1.0 - group['lr'] * group['weight_decay'])

        if grad.ndim < 2:
            st['momentum_buffer'].lerp_(grad, weight=1.0 - beta1)
            st['square_avg'].mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
            scale = 1.0
        else:
            u, s, v_t = reference_randomized_block_power_iteration(grad, group['init_rank'], generator=generator)

            energy = s.square()
            probabilities = energy / energy.sum()
            r_hat = (-torch.sum(probabilities * torch.log(probabilities + 1e-12))).exp()
            r_hat = torch.clamp(r_hat, 1.0, float(group['init_rank']))

            c = group['rank_ema_coef']
            rank_bound = min(group['init_rank'], s.numel())
            # EMA smoothing with bias correction, uniform across steps (matches Ares.py);
            # the prior is the tracked rank initialized to init_rank, so a c > 0 first step
            # yields the full budget after clamping — exactly as the reference behaves
            r_smoothed = (c * st['rank'] + (1.0 - c) * r_hat) / (1.0 - c**step)
            rank = int(torch.clamp(r_smoothed, 1.0, rank_bound))
            st['rank'] = rank

            grad_tilde = (u[:, :rank] * s[:rank]) @ v_t[:rank]
            st['momentum_buffer'].lerp_(grad_tilde, weight=1.0 - beta1)
            st['square_avg'].mul_(beta2).addcmul_(grad_tilde, grad_tilde, value=1.0 - beta2)
            scale = group['scale']

        bias_correction1 = 1.0 - beta1**step
        bias_correction2_sqrt = math.sqrt(1.0 - beta2**step)
        de_nom = st['square_avg'].sqrt().div_(bias_correction2_sqrt).add_(group['eps'])
        step_size = group['lr'] / bias_correction1

        p.addcdiv_(st['momentum_buffer'], de_nom, value=-step_size * scale)


def make_problem():
    torch.manual_seed(1234)
    return torch.randn(4, 6), torch.randn(4, 8)


def run_ares_problem(options, projection_seed=42, steps=20):
    x, target = make_problem()
    torch.manual_seed(projection_seed)

    weight = torch.zeros(8, 6, requires_grad=True)
    bias = torch.zeros(8, requires_grad=True)
    optimizer = build_optimizer('ares', [weight, bias], **options)

    for _ in range(steps):
        optimizer.zero_grad()
        ((x @ weight.T + bias - target) ** 2).sum().backward()
        optimizer.step()

    return weight.detach().clone(), bias.detach().clone()


def run_reference_problem(options, projection_seed=42, steps=20):
    x, target = make_problem()
    torch.manual_seed(projection_seed)

    weight = torch.zeros(8, 6, requires_grad=True)
    bias = torch.zeros(8, requires_grad=True)
    params = [weight, bias]

    group = {
        'lr': options.get('lr', 1e-2),
        'betas': options.get('betas', (0.9, 0.95)),
        'eps': options.get('eps', 1e-8),
        'weight_decay': options.get('weight_decay', 0.0),
        'scale': options.get('scale', 1.0),
        'init_rank': options.get('init_rank', 32),
        'rank_ema_coef': options.get('rank_ema_coef', 0.0),
    }
    state = {
        p: {
            'step': 0,
            'momentum_buffer': torch.zeros_like(p),
            'square_avg': torch.zeros_like(p),
            'rank': group['init_rank'],
        }
        for p in params
    }

    for _ in range(steps):
        loss = ((x @ weight.T + bias - target) ** 2).sum()
        grad_w, grad_b = torch.autograd.grad(loss, params)
        weight.grad, bias.grad = grad_w, grad_b

        reference_ares_step(params, state, group)

        weight.grad, bias.grad = None, None

    return weight.detach().clone(), bias.detach().clone()


class TestAresParameters:
    @pytest.mark.parametrize(
        ('param_name', 'param_value', 'error'),
        [
            ('lr', -0.1, NegativeLRError),
            ('eps', -0.1, ValueError),
            ('weight_decay', -0.1, ValueError),
            ('betas', (-0.1, 0.95), ValueError),
            ('betas', (0.9, 1.0), ValueError),
            ('init_rank', 0, ValueError),
            ('rank_ema_coef', -0.1, ValueError),
            ('rank_ema_coef', 1.0, ValueError),
        ],
    )
    def test_invalid_parameters(self, param_name, param_value, error):
        with pytest.raises(error):
            load_optimizer('ares')([make_parameter(requires_grad=False)], **{param_name: param_value})


@pytest.mark.parametrize(
    'options',
    [
        {},
        {'rank_ema_coef': 0.9},
        {'scale': 2.0},
    ],
    ids=('defaults', 'rank-ema', 'scale'),
)
def test_parity_with_reference(options):
    zoo_weight, zoo_bias = run_ares_problem(options)
    ref_weight, ref_bias = run_reference_problem(options)

    torch.testing.assert_close(zoo_weight, ref_weight, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(zoo_bias, ref_bias, atol=1e-5, rtol=1e-5)


def test_rank_tracks_dominant_spectrum():
    torch.manual_seed(0)
    u, _ = torch.linalg.qr(torch.randn(16, 4))
    v, _ = torch.linalg.qr(torch.randn(12, 4))
    dominant = (u * torch.tensor([8.0, 7.5, 6.5, 6.0])) @ v.T

    param = make_parameter((16, 12), grad=None)
    param.grad = dominant.clone()

    optimizer = build_optimizer('ares', [param], init_rank=6, rank_ema_coef=0.0)
    optimizer.step()

    assert abs(optimizer.state[param]['rank'] - 4) <= 2


def test_rank_approaches_budget_on_dense_spectrum():
    torch.manual_seed(1)
    q, _ = torch.linalg.qr(torch.randn(12, 12))
    param = make_parameter((12, 12), grad=None)
    param.grad = q @ torch.diag(torch.tensor([1.0] * 10 + [0.01] * 2)) @ q.T

    optimizer = build_optimizer('ares', [param], init_rank=10, rank_ema_coef=0.0)
    optimizer.step()

    assert optimizer.state[param]['rank'] >= 8


def test_rank_ema_bias_correction():
    torch.manual_seed(2)
    grad = torch.randn(12, 12)
    param = make_parameter((12, 12), grad=None)
    param.grad = grad.clone()

    optimizer = build_optimizer('ares', [param], rank_ema_coef=0.9)
    optimizer.step()

    # replay the sketch RNG stream to recover the singular values the optimizer observed
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(2)
        torch.randn(12, 12)
        _, s, _ = reference_randomized_block_power_iteration(grad, 32)

    energy = s.square()
    probabilities = energy / energy.sum()
    r_hat = (-torch.sum(probabilities * torch.log(probabilities + 1e-12))).exp().clamp(1.0, 32.0)

    # reference semantics: the EMA prior is the tracked rank (init_rank), and the step-1
    # bias correction divides by (1 - c), so with c = 0.9 the first step selects the full
    # rank budget after clamping (Ares.py applies this formula uniformly from step 1)
    assert optimizer.state[param]['rank'] == min(32, grad.shape[0])


def test_1d_parameters_match_adamw():
    torch.manual_seed(3)
    grads = [torch.randn(8) for _ in range(10)]

    ares_param = make_parameter((8,), grad=None)
    adamw_param = ares_param.detach().clone().requires_grad_()

    ares = build_optimizer('ares', [ares_param], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-2)
    adamw = torch.optim.AdamW([adamw_param], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=1e-2)

    for grad in grads:
        ares_param.grad = grad.clone()
        adamw_param.grad = grad.clone()

        ares.step()
        adamw.step()

    torch.testing.assert_close(ares_param, adamw_param)


def test_determinism():
    same_weight_a, _ = run_ares_problem({}, projection_seed=42)
    same_weight_b, _ = run_ares_problem({}, projection_seed=42)
    other_weight, _ = run_ares_problem({}, projection_seed=43)

    torch.testing.assert_close(same_weight_a, same_weight_b, rtol=0.0, atol=0.0)
    assert not torch.equal(same_weight_a, other_weight)


def test_no_grad_parameter():
    param = make_parameter(grad=None)
    optimizer = build_optimizer('ares', [param])
    optimizer.step()

    assert len(optimizer.state) == 0
