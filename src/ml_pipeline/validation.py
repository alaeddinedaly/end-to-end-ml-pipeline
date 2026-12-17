from sklearn.model_selection import KFold, cross_validate
from sklearn.model_selection import KFold, GroupKFold, cross_validate

def cross_validate_model(model, X, y, cv=5):
    kfold = KFold(
        n_splits=cv,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }

    results = cross_validate(
        model,
        X,
        y,
        cv=kfold,
        scoring=scoring,
        n_jobs=-1
    )

    return {
        "mae_mean": -results["test_mae"].mean(),
        "mae_std": results["test_mae"].std(),

        "rmse_mean": -results["test_rmse"].mean(),
        "rmse_std": results["test_rmse"].std(),

        "r2_mean": results["test_r2"].mean(),
        "r2_std": results["test_r2"].std()
    }


def cross_validate_grouped_model(model, X, y, groups, cv=5):
    group_kfold = GroupKFold(n_splits=cv)

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2"
    }

    results = cross_validate(
        model,
        X,
        y,
        groups=groups,
        cv=group_kfold,
        scoring=scoring,
        n_jobs=-1
    )

    return {
        "mae_mean": -results["test_mae"].mean(),
        "mae_std": results["test_mae"].std(),
        "rmse_mean": -results["test_rmse"].mean(),
        "rmse_std": results["test_rmse"].std(),
        "r2_mean": results["test_r2"].mean(),
        "r2_std": results["test_r2"].std()
    }