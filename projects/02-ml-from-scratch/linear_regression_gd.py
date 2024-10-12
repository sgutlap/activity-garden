import numpy as np


class LinearRegressionGD:
    def __init__(self, lr: float = 0.05, epochs: int = 400):
        self.lr = lr
        self.epochs = epochs
        self.w = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> None:
        n, d = x.shape
        self.w = np.zeros(d)
        for _ in range(self.epochs):
            y_hat = x @ self.w
            grad = (2.0 / n) * (x.T @ (y_hat - y))
            self.w -= self.lr * grad

    def predict(self, x: np.ndarray) -> np.ndarray:
        return x @ self.w


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 2))
    true_w = np.array([2.4, -1.1])
    y = x @ true_w + rng.normal(scale=0.2, size=300)

    model = LinearRegressionGD()
    model.fit(x, y)
    print("learned w:", model.w)
