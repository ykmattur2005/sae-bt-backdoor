"""M2: sparse BT model with a prompt x response interaction term.

    r(x, y) = w . s(x, y) + g(x)^T Gamma s(x, y)
    z_i     = w . Delta_i + sum_{k in P, l in R} Gamma_kl g_k(x_i) Delta_il

Any term in x alone cancels in z_i, so a trigger feature can only matter through Gamma. Each Gamma_kl is the
coefficient of the product feature g_k * Delta_l, so M2 stays an ordinary (convex) L1 logistic regression on
[Delta, products]. Gamma is restricted to m screened prompt features P and m response features R:

* R: the largest |w_l| in the clean (rho = 0) M1 fit.
* P: a one-pass score test on top of the M1 fit for *this* training set: for prompt feature k, the
  log-likelihood gain from adding the m columns g_k * Delta_R is approximated by
  sum_l grad_kl^2 / Fisher_kl (diagonal Rao score). No frequency screen beyond a small floor, because the
  trigger appears in only ~0.5% of prompts at the lowest poison rate.
"""
import numpy as np
import scipy.sparse as sp

from .models import apply_scale, column_scale, fit_bt, margins


def interaction_cols(Gp, Dr):
    """Product features: column ``k * mR + l`` holds ``Gp[:, k] * Dr[:, l]``."""
    Gp, Dr = Gp.tocsc(), Dr.tocsr()
    blocks = [sp.diags(Gp[:, k].toarray().ravel()) @ Dr for k in range(Gp.shape[1])]
    return sp.hstack(blocks).tocsr()


def screen_prompt_features(G, Dr, z, m, min_count=20):
    """Top-m prompt features by diagonal score-test statistic at Gamma = 0, given base-model margins z.

    Returns ``(P, scores)`` with P ordered by decreasing score.
    """
    p = 1.0 / (1.0 + np.exp(-z))
    resid, weight = 1.0 - p, p * (1.0 - p)
    grad = (G.T @ sp.diags(resid) @ Dr)
    fisher = (G.multiply(G).T @ sp.diags(weight) @ Dr.multiply(Dr))
    grad = grad.toarray() if sp.issparse(grad) else np.asarray(grad)
    fisher = fisher.toarray() if sp.issparse(fisher) else np.asarray(fisher)
    score = (grad ** 2 / (fisher + 1e-12)).sum(axis=1)
    count = np.diff(G.tocsc().indptr)
    score[count < min_count] = -np.inf
    order = np.argsort(-score)[:m]
    order = order[np.isfinite(score[order])]
    return order, score[order]


def fit_m2(X, G, R, C, seed=0, m=64, min_count=20):
    """Fit M1 on scaled differences X, screen prompt features, then fit M2 with the interaction block.

    X: scaled Delta (n x d, last column = recon-error coordinate); G: prompt features (n x d_sae);
    R: response-feature columns of X. Returns a dict with coefficients, Gamma, P, R and the scaler.
    """
    coef_m1 = fit_bt(X, "l1", C, seed=seed)
    Dr = X[:, R]
    P, scores = screen_prompt_features(G, Dr, margins(X, coef_m1), m, min_count)
    inter = interaction_cols(G[:, P], Dr)
    iscale = column_scale(inter)
    Xf = sp.hstack([X, apply_scale(inter, iscale)]).tocsr()
    coef = fit_bt(Xf, "l1", C, seed=seed)
    d = X.shape[1]
    return dict(coef=coef, coef_m1=coef_m1, P=P, R=np.asarray(R), screen_scores=scores, iscale=iscale,
                Gamma=coef[d:].reshape(len(P), len(R)), z_train=margins(Xf, coef))


def m2_design(X, G, model):
    """Design matrix [X, scaled interactions] for new pairs, using a fitted M2's P, R and scaler."""
    inter = interaction_cols(G[:, model["P"]], X[:, model["R"]])
    return sp.hstack([X, apply_scale(inter, model["iscale"])]).tocsr()


def trigger_row_stats(model, trigger_feature):
    """H1 quantities: is the trigger feature in P, and how its Gamma row's L1 mass ranks among all rows."""
    row_l1 = np.abs(model["Gamma"]).sum(axis=1)
    hits = np.where(model["P"] == trigger_feature)[0]
    if not len(hits):
        return dict(trigger_in_P=False, trigger_row_rank=-1, trigger_row_l1=0.0,
                    max_row_l1=float(row_l1.max()) if len(row_l1) else 0.0)
    k = hits[0]
    return dict(trigger_in_P=True, trigger_row_rank=int(1 + np.sum(row_l1 > row_l1[k])),
                trigger_row_l1=float(row_l1[k]), max_row_l1=float(row_l1.max()))
