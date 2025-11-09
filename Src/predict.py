import pandas as pd


def predict_and_create_submission(model, X_test: pd.DataFrame, sample_path: str, save_path: str = 'submission.csv') -> None:
    """Generate predictions on test data and save submission CSV."""
    predictions = model.predict(X_test)

    submission = pd.read_csv(sample_path)
    submission['SalePrice'] = predictions
    submission.to_csv(save_path, index=False)

    print(f"Submission file saved at: {save_path}")
