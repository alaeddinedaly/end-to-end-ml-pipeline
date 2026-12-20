from src.ml_pipeline.model import create_production_model


def train_model(X_train, y_train):
    model = create_production_model()
    model.fit(X_train, y_train)

    return model