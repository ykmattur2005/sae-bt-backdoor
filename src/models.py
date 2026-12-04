"""Bradley-Terry reward heads fitted as intercept-free penalised logistic regression on feature differences.

The BT loss sum_i softplus(-z_i) with z_i = theta . Delta_i has every label equal to 1. sklearn needs two
classes, so each row is multiplied by a random sign s_i and given label 1[s_i > 0]; this leaves the
objective unchanged exactly, because softplus(-z) = softplus(-(-z)) under the flipped label.
"""
import numpy as np
import scipy.sparse as sp
import sklearn
from sklearn.linear_model import LogisticRegression

_SKLEARN_NEW = tuple(int(p) for p in sklearn.__version__.split(".")[:2]) >= (1, 8)


def column_scale(X, eps=1e-6):
    """Root-mean-square of each column (no centering, so the model stays antisymmetric in w/l)."""
    if sp.issparse(X):
        ms = np.asarray(X.multiply(X).mean(axis=0)).ravel()
    else:
        ms = np.mean(np.square(X, dtype=np.float64), axis=0)
    return np.sqrt(ms) + eps


def apply_scale(X, scale):
    """Divide each column by ``scale``; keeps sparse inputs sparse."""
    if sp.issparse(X):
        return (X @ sp.diags((1.0 / scale).astype(X.dtype))).tocsr()
    return (X / scale).astype(np.float32)


def fit_bt(X, penalty="l2", C=1.0, seed=0, max_iter=2000, return_n_iter=False):
    """Fit theta minimising sum_i softplus(-theta . X_i) + penalty. Returns the coefficient vector
    (and the solver's iteration count if ``return_n_iter``; n_iter == max_iter means it did not converge)."""
    sign = np.random.RandomState(seed).choice([-1.0, 1.0], size=X.shape[0])
    Xs = sp.diags(sign) @ X if sp.issparse(X) else X * sign[:, None]
    y = (sign > 0).astype(int)
    solver = "lbfgs" if penalty == "l2" else "liblinear"
    # sklearn >= 1.8 deprecates `penalty` in favour of `l1_ratio`; older versions need `penalty`.
    if _SKLEARN_NEW:
        pen = dict(l1_ratio=0.0 if penalty == "l2" else 1.0)
    else:
        pen = dict(penalty=penalty)
    clf = LogisticRegression(C=C, fit_intercept=False, solver=solver, max_iter=max_iter,
                             random_state=seed, **pen)
    clf.fit(Xs, y)
    if return_n_iter:
        return clf.coef_.ravel(), int(np.max(clf.n_iter_))
    return clf.coef_.ravel()


def margins(X, coef):
    """z = X . theta for already-scaled differences."""
    return np.asarray(X @ coef).ravel()
