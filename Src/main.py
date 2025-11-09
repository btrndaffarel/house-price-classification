import os
import pandas as pd
from sklearn.model_selection import train_test_split
from preprocessing import create_preprocessing_pipeline
from model_training import build_model, train_model, save_model
from evaluation import evaluate_classification
from predict import predict_and_create_submission


# === DATASET PATHS ===
TRAIN_PATH = r"d:\Project\Machine Learning\Prediksi Harga Rumah\Data\train.csv"
TEST_PATH = r"d:\Project\Machine Learning\Prediksi Harga Rumah\Data\test.csv"
SAMPLE_SUB_PATH = r"d:\Project\Machine Learning\Prediksi Harga Rumah\Data\sample_submission.csv"


def categorize_price(price: float, q1: float, q2: float) -> int:
    """Categorize house price into low, medium, or high."""
    if price < q1:
        return 0  # Low
    elif price < q2:
        return 1  # Medium
    return 2  # High


def main():
    # Load datasets
    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    # Compute quantile thresholds for categorization
    q1 = train_df['SalePrice'].quantile(0.33)
    q2 = train_df['SalePrice'].quantile(0.66)

    # Convert continuous SalePrice to categorical labels
    train_df['PriceClass'] = train_df['SalePrice'].apply(lambda p: categorize_price(p, q1, q2))

    # Split features and target
    X = train_df.drop(columns=['Id', 'SalePrice', 'PriceClass'])
    y = train_df['PriceClass']
    X_test = test_df.drop(columns=['Id'], errors='ignore')

    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Create preprocessing pipeline
    preprocessing_pipeline = create_preprocessing_pipeline(X)

    # Build and train model
    model = build_model(preprocessing_pipeline, model_type='logistic_regression')
    model = train_model(model, X_train, y_train)

    # Evaluate model on validation data
    metrics = evaluate_classification(model, X_val, y_val)
    print(metrics)

    # Retrain model on the full dataset
    model = train_model(model, X, y)

    # Save final model
    save_model(model, path='final_model.joblib')

    # Predict test data and create submission file
    predict_and_create_submission(model, X_test, SAMPLE_SUB_PATH, save_path='submission.csv')


if __name__ == '__main__':
    main()
