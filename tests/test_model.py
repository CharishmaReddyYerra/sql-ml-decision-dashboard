from sql_ml_decision_dashboard.model import brier_score, predict, train


def test_model_orders_simple_examples():
    rows = [[0.0], [0.1], [0.9], [1.0]]
    labels = [0, 0, 1, 1]
    model = train(rows, labels, epochs=300)
    low, high = predict(model, [[0.05], [0.95]])
    assert low < high


def test_brier_score_zero_for_perfect_probabilities():
    assert brier_score([1, 0], [1.0, 0.0]) == 0.0

