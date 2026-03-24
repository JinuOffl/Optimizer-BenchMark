"""
Pure NumPy implementations of first-order and second-order optimizers.

First-order:  SGD, SGD+Momentum, RMSProp, Adam
Second-order: L-BFGS (Limited-memory Broyden–Fletcher–Goldfarb–Shanno)
              Newton-CG (Conjugate-Gradient Newton method)
"""

import numpy as np
from typing import Callable, List, Tuple, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────────────

class Optimizer:
    """Abstract base optimizer."""

    def __init__(self, name: str):
        self.name = name
        self.iteration = 0
        self.loss_history: List[float] = []
        self.grad_norm_history: List[float] = []

    def step(self, params: np.ndarray,
             loss_fn: Callable, grad_fn: Callable) -> np.ndarray:
        raise NotImplementedError

    def reset(self):
        self.iteration = 0
        self.loss_history = []
        self.grad_norm_history = []


# ─────────────────────────────────────────────────────────────────────────────
# First-order optimizers
# ─────────────────────────────────────────────────────────────────────────────

class SGD(Optimizer):
    """Vanilla Stochastic Gradient Descent."""

    def __init__(self, lr: float = 0.01):
        super().__init__("SGD")
        self.lr = lr

    def step(self, params, loss_fn, grad_fn):
        loss = loss_fn(params)
        grad = grad_fn(params)
        self.loss_history.append(float(loss))
        self.grad_norm_history.append(float(np.linalg.norm(grad)))
        params = params - self.lr * grad
        self.iteration += 1
        return params


class SGDMomentum(Optimizer):
    """SGD with Momentum (Polyak's heavy-ball method)."""

    def __init__(self, lr: float = 0.01, momentum: float = 0.9):
        super().__init__("SGD+Momentum")
        self.lr = lr
        self.momentum = momentum
        self.velocity: Optional[np.ndarray] = None

    def reset(self):
        super().reset()
        self.velocity = None

    def step(self, params, loss_fn, grad_fn):
        loss = loss_fn(params)
        grad = grad_fn(params)
        self.loss_history.append(float(loss))
        self.grad_norm_history.append(float(np.linalg.norm(grad)))
        if self.velocity is None:
            self.velocity = np.zeros_like(params)
        self.velocity = self.momentum * self.velocity - self.lr * grad
        params = params + self.velocity
        self.iteration += 1
        return params


class RMSProp(Optimizer):
    """RMSProp optimizer."""

    def __init__(self, lr: float = 0.001, decay: float = 0.9,
                 eps: float = 1e-8):
        super().__init__("RMSProp")
        self.lr = lr
        self.decay = decay
        self.eps = eps
        self.sq_grad: Optional[np.ndarray] = None

    def reset(self):
        super().reset()
        self.sq_grad = None

    def step(self, params, loss_fn, grad_fn):
        loss = loss_fn(params)
        grad = grad_fn(params)
        self.loss_history.append(float(loss))
        self.grad_norm_history.append(float(np.linalg.norm(grad)))
        if self.sq_grad is None:
            self.sq_grad = np.zeros_like(params)
        self.sq_grad = self.decay * self.sq_grad + (1 - self.decay) * grad ** 2
        params = params - self.lr * grad / (np.sqrt(self.sq_grad) + self.eps)
        self.iteration += 1
        return params


class Adam(Optimizer):
    """Adam optimizer (Kingma & Ba, 2015)."""

    def __init__(self, lr: float = 0.001, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8):
        super().__init__("Adam")
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m: Optional[np.ndarray] = None
        self.v: Optional[np.ndarray] = None

    def reset(self):
        super().reset()
        self.m = None
        self.v = None

    def step(self, params, loss_fn, grad_fn):
        loss = loss_fn(params)
        grad = grad_fn(params)
        self.loss_history.append(float(loss))
        self.grad_norm_history.append(float(np.linalg.norm(grad)))
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        t = self.iteration + 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad ** 2
        m_hat = self.m / (1 - self.beta1 ** t)
        v_hat = self.v / (1 - self.beta2 ** t)
        params = params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        self.iteration += 1
        return params


# ─────────────────────────────────────────────────────────────────────────────
# Second-order optimizers
# ─────────────────────────────────────────────────────────────────────────────

class LBFGS(Optimizer):
    """
    L-BFGS: Limited-memory BFGS with Wolfe line-search.

    The two-loop recursion (Nocedal 1980) approximates the inverse Hessian
    using the m most recent (s, y) curvature pairs.
    """

    def __init__(self, lr: float = 1.0, history_size: int = 10,
                 max_iter_ls: int = 25,
                 c1: float = 1e-4, c2: float = 0.9):
        super().__init__("L-BFGS")
        self.lr = lr
        self.m = history_size
        self.max_iter_ls = max_iter_ls
        self.c1 = c1          # Armijo condition
        self.c2 = c2          # curvature condition (strong Wolfe)
        # circular buffers
        self._s: List[np.ndarray] = []   # param differences
        self._y: List[np.ndarray] = []   # grad differences
        self._rho: List[float] = []
        self._prev_grad: Optional[np.ndarray] = None
        self._prev_params: Optional[np.ndarray] = None

    def reset(self):
        super().reset()
        self._s = []
        self._y = []
        self._rho = []
        self._prev_grad = None
        self._prev_params = None

    # ── two-loop L-BFGS recursion ──────────────────────────────────────────
    def _two_loop(self, grad: np.ndarray) -> np.ndarray:
        q = grad.copy()
        alphas = []
        k = len(self._s)
        for i in range(k - 1, -1, -1):
            alpha_i = self._rho[i] * np.dot(self._s[i], q)
            alphas.append(alpha_i)
            q = q - alpha_i * self._y[i]

        # Initial Hessian scaling H0 = (s·y)/(y·y) * I
        if k > 0:
            gamma = (np.dot(self._s[-1], self._y[-1]) /
                     (np.dot(self._y[-1], self._y[-1]) + 1e-12))
        else:
            gamma = 1.0
        r = gamma * q

        for i in range(k):
            beta = self._rho[i] * np.dot(self._y[i], r)
            r = r + self._s[i] * (alphas[k - 1 - i] - beta)
        return r  # H * grad (search direction = -r)

    # ── strong Wolfe line-search ───────────────────────────────────────────
    def _wolfe_line_search(self, params, loss_fn, grad_fn,
                           direction, f0, g0_dot_d):
        alpha, alpha_lo, alpha_hi = self.lr, 0.0, None
        f_lo = f0
        max_alpha = 50.0
        bracket_found = False

        for _ in range(self.max_iter_ls):
            x_new = params + alpha * direction
            f_new = loss_fn(x_new)
            g_new = grad_fn(x_new)
            g_new_dot_d = np.dot(g_new, direction)

            # Armijo violation or worse than previous
            if f_new > f0 + self.c1 * alpha * g0_dot_d or (
                    bracket_found and f_new >= f_lo):
                alpha_hi = alpha
                bracket_found = True
            else:
                if abs(g_new_dot_d) <= -self.c2 * g0_dot_d:
                    return alpha, x_new, f_new, g_new          # success
                if g_new_dot_d >= 0:
                    alpha_hi = alpha
                    bracket_found = True
                alpha_lo = alpha
                f_lo = f_new

            if alpha_hi is not None:
                alpha = 0.5 * (alpha_lo + alpha_hi)
            else:
                alpha = min(alpha * 2.0, max_alpha)

        # fallback: return best we have
        x_new = params + alpha * direction
        return alpha, x_new, loss_fn(x_new), grad_fn(x_new)

    def step(self, params, loss_fn, grad_fn):
        loss = loss_fn(params)
        grad = grad_fn(params)
        self.loss_history.append(float(loss))
        self.grad_norm_history.append(float(np.linalg.norm(grad)))

        # Update curvature pairs from previous step
        if self._prev_params is not None:
            s = params - self._prev_params
            y = grad - self._prev_grad
            sy = np.dot(s, y)
            if sy > 1e-10:
                if len(self._s) == self.m:
                    self._s.pop(0); self._y.pop(0); self._rho.pop(0)
                self._s.append(s)
                self._y.append(y)
                self._rho.append(1.0 / sy)

        # Search direction
        direction = -self._two_loop(grad)
        g_dot_d = np.dot(grad, direction)
        if g_dot_d >= 0:            # not a descent direction — reset
            direction = -grad
            g_dot_d = -np.dot(grad, grad)

        # Line search
        _, params_new, _, _ = self._wolfe_line_search(
            params, loss_fn, grad_fn, direction, loss, g_dot_d)

        self._prev_params = params.copy()
        self._prev_grad = grad.copy()
        self.iteration += 1
        return params_new


class NewtonCG(Optimizer):
    """
    Newton-CG: Newton's method with Conjugate-Gradient Hessian solve.

    Uses finite-difference Hessian-vector products to avoid forming the
    full Hessian, making it practical for moderate-size problems.
    """

    def __init__(self, lr: float = 1.0, cg_tol: float = 0.5,
                 max_cg_iter: int = 50, hv_eps: float = 1e-5):
        super().__init__("Newton-CG")
        self.lr = lr
        self.cg_tol = cg_tol
        self.max_cg_iter = max_cg_iter
        self.hv_eps = hv_eps

    def _hessian_vector_product(self, params, grad_fn, v):
        """Finite-difference approximation: (g(x+εv) - g(x-εv)) / (2ε)."""
        eps = self.hv_eps
        return (grad_fn(params + eps * v) - grad_fn(params - eps * v)) / (2 * eps)

    def _cg_solve(self, params, grad_fn, b, tol):
        """Solve H·p = -b via CG with early termination (inexact Newton)."""
        p = np.zeros_like(b)
        r = -b.copy()
        d = r.copy()
        r_dot = np.dot(r, r)
        tol_sq = (tol * np.linalg.norm(b)) ** 2

        for _ in range(self.max_cg_iter):
            if r_dot < tol_sq:
                break
            Hd = self._hessian_vector_product(params, grad_fn, d)
            dHd = np.dot(d, Hd)
            if dHd <= 0:            # negative curvature — truncate
                break
            alpha = r_dot / dHd
            p += alpha * d
            r -= alpha * Hd
            r_dot_new = np.dot(r, r)
            beta = r_dot_new / r_dot
            d = r + beta * d
            r_dot = r_dot_new
        return p

    def step(self, params, loss_fn, grad_fn):
        loss = loss_fn(params)
        grad = grad_fn(params)
        self.loss_history.append(float(loss))
        self.grad_norm_history.append(float(np.linalg.norm(grad)))

        direction = self._cg_solve(params, grad_fn, grad, self.cg_tol)
        # Simple backtracking line search
        alpha = self.lr
        for _ in range(20):
            if loss_fn(params + alpha * direction) < loss - 1e-4 * alpha * np.dot(grad, direction):
                break
            alpha *= 0.5

        self.iteration += 1
        return params + alpha * direction
