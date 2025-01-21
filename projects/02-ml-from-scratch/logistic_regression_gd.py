import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


class LogisticRegressionGD:
    def __init__(self, lr: float = 0.1, epochs: int = 500):
        self.lr = lr
        self.epochs = epochs
        self.w = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        n, d = x.shape
        self.w = np.zeros(d)
        for _ in range(self.epochs):
            p = sigmoid(x @ self.w)
            grad = (x.T @ (p - y)) / n
            self.w -= self.lr * grad

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return sigmoid(x @ self.w)

    def predict(self, x: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(x) >= threshold).astype(int)


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 2))
    y = ((1.4 * x[:, 0] - 0.9 * x[:, 1]) > 0.2).astype(int)

    model = LogisticRegressionGD()
    model.fit(x, y)
    preds = model.predict(x)
    acc = (preds == y).mean()
    print("train acc:", round(float(acc), 4))
