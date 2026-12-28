"""Research only. Predict a positive net outcome conditional on the limit filling."""
import numpy as np


def probability_review(dev, valid, incumbent):
    """Fit on matured development fills only. Use a predeclared 50% hurdle."""
    fills = [r for r in dev if r["filled"]]
    x = np.array([r["feat"] for r in fills], dtype=float)
    y = np.array([r["r"] > 0 for r in fills], dtype=float)
    test = np.array([r["feat"] for r in valid], dtype=float)
    if (len(fills) < 200 or not valid or y.min() == y.max()
            or max(r["exit_ts"] for r in fills) >= min(r["entry_ts"] for r in valid)
            or not np.isfinite(x).all() or not np.isfinite(test).all()):
        raise ValueError("Invalid or overlapping win study")
    mu, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1

    def design(rows):
        return np.column_stack((np.ones(len(rows)), np.clip((rows-mu)/scale, -6, 6)))

    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    # L2 logistic regression with an unpenalized intercept.
    a = design(x)
    weights = np.zeros(a.shape[1])
    penalty = np.eye(len(weights)) * (len(x) * .01)
    penalty[0, 0] = 0
    for _ in range(25):
        p = sigmoid(a @ weights)
        hessian = (a.T * (p * (1-p))) @ a + penalty
        delta = np.linalg.solve(hessian, a.T @ (p-y) + penalty @ weights)
        weights -= delta
        if np.max(abs(delta)) < 1e-8:
            break
    else:
        raise ValueError("Unstable logistic fit")
    prob = sigmoid(design(test) @ weights)
    # Holdout labels are used only for diagnostics, never for selection.
    mask = np.array([r["filled"] for r in valid], bool)
    actual = np.array([r["r"] > 0 for r in valid], float)[mask]
    report = dict(train_fills=len(y), test_fills=len(actual), train_base_rate=float(y.mean()))
    if len(actual):
        report.update(brier=float(np.mean((prob[mask]-actual)**2)),
                      constant_brier=float(np.mean((y.mean()-actual)**2)))
    return np.where(prob >= .5, incumbent, 0.), report
