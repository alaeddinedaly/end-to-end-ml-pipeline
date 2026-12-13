from src.ml_pipeline.model import create_model_pipeline


def train_model(X_train, y_train):
    model = create_model_pipeline()

    model.fit(X_train, y_train)

    return model