import numpy as np
from sklearn.metrics import f1_score


def classification_metrics(y_true, y_pred, num_classes):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    assert y_true.shape == y_pred.shape and y_true.ndim == 1 and len(y_true)
    assert np.all((0 <= y_true) & (y_true < num_classes))
    assert np.all((-1 <= y_pred) & (y_pred < num_classes))
    correct = int(np.count_nonzero(y_true == y_pred))
    return {"accuracy": correct / len(y_true),
            "macro_f1": f1_score(y_true, y_pred, average="macro", labels=range(num_classes),
                                 zero_division=0),
            "n": len(y_true), "correct": correct, "invalid_rate": float(np.mean(y_pred == -1))}
