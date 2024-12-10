import numpy as np

class LinearSVM:
    def __init__(self, lr=0.01, epochs=200, C=1.0):
        self.lr = lr
        self.epochs = epochs
        self.C = C
        self.w = None
        self.b = 0.0

    def fit(self, x, y):
        n, d = x.shape
        self.w = np.zeros(d)
        y_ = np.where(y == 0, -1, 1)
        for _ in range(self.epochs):
            margin = y_ * (x @ self.w + self.b)
            mask = margin < 1
            grad_w = self.w - self.C * (x[mask].T @ y_[mask]) / n
            grad_b = -self.C * y_[mask].sum() / n
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b

    def predict(self, x):
        return (x @ self.w + self.b > 0).astype(int)

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.normal(size=(120, 2))
    y = (x[:, 0] - x[:, 1] > 0).astype(int)
    model = LinearSVM()
    model.fit(x, y)
    preds = model.predict(x)
    print("train acc:", (preds == y).mean())
