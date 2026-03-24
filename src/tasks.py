"""
Benchmark tasks:

1. LinearRegression   – convex quadratic, well-conditioned
2. RidgeRegression    – convex quadratic with L2 regularisation
3. LogisticRegression – non-linear, convex classification loss
4. NeuralNetRegression – non-convex MLP regression (2 hidden layers)
5. RosenbrockTask     – classic non-convex stress-test

Each task exposes:
    .loss(params)  -> scalar
    .grad(params)  -> 1-D numpy array (same shape as params)
    .initial_params() -> 1-D numpy array
    .n_params      -> int
    .name          -> str
"""

import numpy as np
from sklearn.datasets import make_regression, make_classification
from sklearn.preprocessing import StandardScaler


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-z)),
                    np.exp(z) / (1 + np.exp(z)))


def softplus(z, beta=1.0):
    return np.log1p(np.exp(beta * z)) / beta


# ─────────────────────────────────────────────────────────────────────────────
# Task 1 – Linear Regression (MSE)
# ─────────────────────────────────────────────────────────────────────────────

class LinearRegression:
    name = "Linear Regression (MSE)"

    def __init__(self, n_samples=300, n_features=20, noise=0.1, seed=42):
        rng = np.random.default_rng(seed)
        X, y = make_regression(n_samples=n_samples, n_features=n_features,
                               noise=noise * 100, random_state=seed)
        scaler = StandardScaler()
        self.X = scaler.fit_transform(X)
        self.y = (y - y.mean()) / y.std()
        self.n_params = n_features + 1  # weights + bias
        self._init = rng.standard_normal(self.n_params) * 0.1

    def _forward(self, params):
        w, b = params[:-1], params[-1]
        return self.X @ w + b

    def loss(self, params):
        residuals = self._forward(params) - self.y
        return 0.5 * np.mean(residuals ** 2)

    def grad(self, params):
        n = len(self.y)
        residuals = self._forward(params) - self.y
        dw = self.X.T @ residuals / n
        db = np.mean(residuals)
        return np.append(dw, db)

    def initial_params(self):
        return self._init.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Task 2 – Ridge Regression
# ─────────────────────────────────────────────────────────────────────────────

class RidgeRegression:
    name = "Ridge Regression (MSE + L2)"

    def __init__(self, n_samples=300, n_features=50,
                 noise=0.1, lam=0.01, seed=42):
        rng = np.random.default_rng(seed)
        X, y = make_regression(n_samples=n_samples, n_features=n_features,
                               noise=noise * 100, random_state=seed)
        scaler = StandardScaler()
        self.X = scaler.fit_transform(X)
        self.y = (y - y.mean()) / y.std()
        self.lam = lam
        self.n_params = n_features + 1
        self._init = rng.standard_normal(self.n_params) * 0.1

    def _forward(self, params):
        return self.X @ params[:-1] + params[-1]

    def loss(self, params):
        residuals = self._forward(params) - self.y
        reg = 0.5 * self.lam * np.sum(params[:-1] ** 2)
        return 0.5 * np.mean(residuals ** 2) + reg

    def grad(self, params):
        n = len(self.y)
        residuals = self._forward(params) - self.y
        dw = self.X.T @ residuals / n + self.lam * params[:-1]
        db = np.mean(residuals)
        return np.append(dw, db)

    def initial_params(self):
        return self._init.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Task 3 – Logistic Regression (Binary Cross-Entropy)
# ─────────────────────────────────────────────────────────────────────────────

class LogisticRegression:
    name = "Logistic Regression (BCE)"

    def __init__(self, n_samples=400, n_features=20, seed=42):
        rng = np.random.default_rng(seed)
        X, y = make_classification(n_samples=n_samples, n_features=n_features,
                                   n_informative=10, n_redundant=5,
                                   random_state=seed)
        scaler = StandardScaler()
        self.X = scaler.fit_transform(X)
        self.y = y.astype(float)
        self.n_params = n_features + 1
        self._init = rng.standard_normal(self.n_params) * 0.01

    def _forward(self, params):
        return sigmoid(self.X @ params[:-1] + params[-1])

    def loss(self, params):
        p = self._forward(params)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -np.mean(self.y * np.log(p) + (1 - self.y) * np.log(1 - p))

    def grad(self, params):
        n = len(self.y)
        p = self._forward(params)
        err = p - self.y
        dw = self.X.T @ err / n
        db = np.mean(err)
        return np.append(dw, db)

    def initial_params(self):
        return self._init.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Task 4 – Two-layer MLP Regression (non-convex)
# ─────────────────────────────────────────────────────────────────────────────

class NeuralNetRegression:
    name = "MLP Regression (2-layer, non-convex)"

    def __init__(self, n_samples=300, n_features=10,
                 hidden=16, seed=42):
        rng = np.random.default_rng(seed)
        X, y = make_regression(n_samples=n_samples, n_features=n_features,
                               noise=10, random_state=seed)
        scaler = StandardScaler()
        self.X = scaler.fit_transform(X)
        self.y = (y - y.mean()) / y.std()
        self.n_in = n_features
        self.n_h = hidden

        # pack order: W1 (h×d), b1 (h,), W2 (h,), b2 (1,)
        self.n_params = hidden * n_features + hidden + hidden + 1
        self._init = rng.standard_normal(self.n_params) * 0.1

    def _unpack(self, params):
        d, h = self.n_in, self.n_h
        idx = 0
        W1 = params[idx: idx + h * d].reshape(h, d); idx += h * d
        b1 = params[idx: idx + h]; idx += h
        W2 = params[idx: idx + h]; idx += h
        b2 = params[idx]
        return W1, b1, W2, b2

    def _forward(self, params):
        W1, b1, W2, b2 = self._unpack(params)
        z1 = self.X @ W1.T + b1        # (n, h)
        a1 = np.tanh(z1)
        out = a1 @ W2 + b2             # (n,)
        return z1, a1, out

    def loss(self, params):
        _, _, out = self._forward(params)
        return 0.5 * np.mean((out - self.y) ** 2)

    def grad(self, params):
        n = len(self.y)
        W1, b1, W2, b2 = self._unpack(params)
        z1, a1, out = self._forward(params)

        delta_out = (out - self.y) / n          # (n,)
        dW2 = a1.T @ delta_out                  # (h,)
        db2 = delta_out.sum()

        delta1 = np.outer(delta_out, W2) * (1 - a1 ** 2)   # (n, h)
        dW1 = delta1.T @ self.X                              # (h, d)
        db1 = delta1.sum(axis=0)                             # (h,)

        return np.concatenate([dW1.ravel(), db1, dW2, [db2]])

    def initial_params(self):
        return self._init.copy()


# ─────────────────────────────────────────────────────────────────────────────
# Task 5 – Rosenbrock (stress-test: non-convex, ill-conditioned)
# ─────────────────────────────────────────────────────────────────────────────

class RosenbrockTask:
    name = "Rosenbrock (non-convex stress-test)"

    def __init__(self, dim=10, a=1.0, b=100.0):
        self.dim = dim
        self.a = a
        self.b = b
        self.n_params = dim

    def loss(self, params):
        x = params
        return float(np.sum(self.b * (x[1:] - x[:-1] ** 2) ** 2
                            + (self.a - x[:-1]) ** 2))

    def grad(self, params):
        x = params
        g = np.zeros_like(x)
        g[:-1] += -4 * self.b * (x[1:] - x[:-1] ** 2) * x[:-1] \
                  - 2 * (self.a - x[:-1])
        g[1:] += 2 * self.b * (x[1:] - x[:-1] ** 2)
        return g

    def initial_params(self):
        return np.full(self.dim, -1.0)
