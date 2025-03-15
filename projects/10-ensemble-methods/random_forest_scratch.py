import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import resample

class RandomForest:
    def __init__(self, n_estimators=10, max_depth=3):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.trees = []

    def fit(self, x, y):
        self.trees = []
        for _ in range(self.n_estimators):
            x_samp, y_samp = resample(x, y)
            tree = DecisionTreeClassifier(max_depth=self.max_depth)
            tree.fit(x_samp, y_samp)
            self.trees.append(tree)

    def predict(self, x):
        preds = np.array([tree.predict(x) for tree in self.trees])
        return np.apply_along_axis(lambda row: np.bincount(row).argmax(), 0, preds)

if __name__ == "__main__":
    from sklearn.datasets import make_classification
    x, y = make_classification(n_samples=200, n_features=4, random_state=0)
    model = RandomForest(n_estimators=5, max_depth=2)
    model.fit(x, y)
    preds = model.predict(x)
    print("train acc:", (preds == y).mean())
