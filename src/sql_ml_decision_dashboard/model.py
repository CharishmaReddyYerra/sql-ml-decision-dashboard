from __future__ import annotations

from math import exp


def sigmoid(value: float) -> float:
    if value >= 0:
        z = exp(-value)
        return 1 / (1 + z)
    z = exp(value)
    return z / (1 + z)


def fit_standardizer(rows: list[list[float]]) -> tuple[list[float], list[float]]:
    columns = list(zip(*rows))
    means = [sum(column) / len(column) for column in columns]
    scales = []
    for column, mean in zip(columns, means):
        variance = sum((value - mean) ** 2 for value in column) / len(column)
        scales.append(variance**0.5 or 1.0)
    return means, scales


def transform(rows: list[list[float]], means: list[float], scales: list[float]) -> list[list[float]]:
    return [[(value - mean) / scale for value, mean, scale in zip(row, means, scales)] for row in rows]


def train(rows: list[list[float]], labels: list[int], epochs: int = 800, learning_rate: float = 0.08) -> dict[str, object]:
    means, scales = fit_standardizer(rows)
    x = transform(rows, means, scales)
    weights = [0.0 for _ in x[0]]
    bias = 0.0
    for _ in range(epochs):
        grad = [0.0 for _ in weights]
        grad_b = 0.0
        for row, label in zip(x, labels):
            probability = sigmoid(sum(w * value for w, value in zip(weights, row)) + bias)
            error = probability - label
            grad_b += error
            for index, value in enumerate(row):
                grad[index] += error * value
        for index in range(len(weights)):
            weights[index] -= learning_rate * grad[index] / len(x)
        bias -= learning_rate * grad_b / len(x)
    return {"weights": weights, "bias": bias, "means": means, "scales": scales}


def predict(model: dict[str, object], rows: list[list[float]]) -> list[float]:
    x = transform(rows, model["means"], model["scales"])
    return [sigmoid(sum(w * value for w, value in zip(model["weights"], row)) + model["bias"]) for row in x]


def brier_score(labels: list[int], probabilities: list[float]) -> float:
    return sum((probability - label) ** 2 for label, probability in zip(labels, probabilities)) / len(labels)

