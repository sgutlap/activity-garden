import numpy as np


def summarize_matrix(x: np.ndarray) -> dict:
    if x.ndim != 2:
        raise ValueError("Expected 2D matrix")
    centered = x - x.mean(axis=0, keepdims=True)
    cov = centered.T @ centered / (x.shape[0] - 1)
    return {
        "shape": x.shape,
        "mean": x.mean(axis=0),
        "std": x.std(axis=0),
        "covariance": cov,
    }


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 3))
    out = summarize_matrix(x)
    print("shape:", out["shape"])
    print("mean:", out["mean"])
    print("std:", out["std"])
    print("covariance:\n", out["covariance"])
