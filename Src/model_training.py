from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import joblib


def build_model(preprocessing, model_type: str = 'logistic_regression') -> Pipeline:
    """Build a machine learning model pipeline with preprocessing."""
    if model_type == 'logistic_regression':
        model = LogisticRegression(
            max_iter=2000,
            solver='saga',
            multi_class='multinomial',
            class_weight='balanced'
        )
    else:
        raise ValueError(f"Unsupported model type: {model_type}")

    pipeline = Pipeline([
        ('preprocessing', preprocessing),
        ('model', model)
    ])
    return pipeline


def train_model(model_pipeline: Pipeline, X, y) -> Pipeline:
    """Train the model pipeline."""
    model_pipeline.fit(X, y)
    return model_pipeline


def save_model(model_pipeline: Pipeline, path: str = 'final_model.joblib') -> None:
    """Save trained model pipeline to disk."""
    joblib.dump(model_pipeline, path)
