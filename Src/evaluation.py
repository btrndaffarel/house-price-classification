from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix


def evaluate_classification(model, X_val, y_val) -> dict:
    """Evaluate classification model performance."""
    y_pred = model.predict(X_val)

    acc = accuracy_score(y_val, y_pred)
    f1 = f1_score(y_val, y_pred, average='macro')
    report = classification_report(y_val, y_pred, digits=3)
    cm = confusion_matrix(y_val, y_pred)

    print("=== EVALUATION RESULTS ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"Macro F1-score: {f1:.4f}")
    print("\nClassification Report:\n", report)
    print("\nConfusion Matrix:\n", cm)

    return {"accuracy": acc, "macro_f1": f1}
