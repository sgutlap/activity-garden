import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error


def make_series(n: int = 800, seed: int = 4) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = 0.002 * t
    seasonal = 0.8 * np.sin(2 * np.pi * t / 40)
    noise = rng.normal(scale=0.2, size=n)
    return trend + seasonal + noise


def build_features(y: np.ndarray, lookback: int = 10):
    x_list, y_list = [], []
    for i in range(lookback, len(y)):
        x_list.append(y[i - lookback : i])
        y_list.append(y[i])
    return np.array(x_list), np.array(y_list)


def main() -> None:
    y = make_series()
    x, target = build_features(y)

    split = int(0.8 * len(x))
    x_train, x_test = x[:split], x[split:]
    y_train, y_test = target[:split], target[split:]

    model = Ridge(alpha=1.0)
    model.fit(x_train, y_train)
    preds = model.predict(x_test)
    mae = mean_absolute_error(y_test, preds)
    print("test MAE:", round(float(mae), 4))


if __name__ == "__main__":
    main()
