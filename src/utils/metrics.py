import numpy as np
from sklearn.metrics import accuracy_score, f1_score

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    # Пропускаем логиты через сигмоиду и бинаризуем (порог 0.5)
    probs = 1 / (1 + np.exp(-logits))
    predictions = (probs >= 0.5).astype(int)

    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions)
    return {"accuracy": acc, "f1": f1}
