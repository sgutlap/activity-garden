import numpy as np

class KMeans:
    def __init__(self, k=3, epochs=20):
        self.k = k
        self.epochs = epochs
        self.centers = None

    def fit(self, x):
        rng = np.random.default_rng(1)
        idx = rng.choice(len(x), self.k, replace=False)
        self.centers = x[idx]
        for _ in range(self.epochs):
            labels = np.argmin(((x[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1), axis=1)
            for j in range(self.k):
                if (labels == j).any():
                    self.centers[j] = x[labels == j].mean(axis=0)
        return self

    def predict(self, x):
        return np.argmin(((x[:, None, :] - self.centers[None, :, :]) ** 2).sum(-1), axis=1)

if __name__ == "__main__":
    rng = np.random.default_rng(2)
    x = rng.normal(size=(90, 2))
    model = KMeans(k=3)
    model.fit(x)
    print("centers:\n", model.centers)
    print("labels:", np.bincount(model.predict(x)))
