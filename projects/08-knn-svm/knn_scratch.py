import numpy as np
from collections import Counter

class KNNClassifier:
    def __init__(self, k=3):
        self.k = k
        self.x_train = None
        self.y_train = None

    def fit(self, x, y):
        self.x_train = x
        self.y_train = y

    def predict(self, x):
        preds = []
        for xi in x:
            dists = np.linalg.norm(self.x_train - xi, axis=1)
            idx = np.argsort(dists)[:self.k]
            votes = self.y_train[idx]
            preds.append(Counter(votes).most_common(1)[0][0])
        return np.array(preds)

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    x = rng.normal(size=(100, 2))
    y = (x[:, 0] + x[:, 1] > 0).astype(int)
    model = KNNClassifier(k=5)
    model.fit(x, y)
    preds = model.predict(x)
    print("train acc:", (preds == y).mean())
