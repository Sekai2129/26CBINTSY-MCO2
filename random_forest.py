import joblib
import config
import data_preprocessing as dp
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, GridSearchCV, PredefinedSplit
from sklearn.ensemble import RandomForestClassifier

N_ESTIMATORS = [100, 200]
MAX_DEPTH = [5, 10, 20]
MIN_SAMPLES_SPLIT = [2, 5]
MIN_SAMPLES_LEAF = [1, 2]
MAX_FEATURES = ['sqrt', 'log2']
CLASS_WEIGHT = [None, 'balanced']
RANDOM_STATE = 20
TARGET_COLUMN = "blue_wins"

def hyperparam_setup():
    x_training, y_training, x_validation, y_validation, x_test, y_test = dp.load_prepared_data('rf')

    x_full = np.concatenate([x_training, x_validation])
    y_full = np.concatenate([y_training, y_validation])
    test_fold = np.concatenate([np.full(len(x_training), -1), np.zeros(len(x_validation))])
    cross_validation = PredefinedSplit(test_fold)

    param_grid = {
        'n_estimators': N_ESTIMATORS,
        'max_depth': MAX_DEPTH,
        'min_samples_split': MIN_SAMPLES_SPLIT,
        'min_samples_leaf': MIN_SAMPLES_LEAF,
        'max_features': MAX_FEATURES,
        'class_weight': CLASS_WEIGHT
    }
    configurations = param_grid

    return configurations, x_full, y_full, cross_validation

def random_forest_classifier(configurations, x_full, y_full, cross_validation):
    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
        param_grid=configurations,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision",
            "recall": "recall",
            "f1": "f1",
            "roc_auc": "roc_auc"
        },
        cv=cross_validation,
        n_jobs=-1,
        refit="roc_auc",
        verbose=2,
        return_train_score=True
    )
    grid_search.fit(x_full, y_full)

    return grid_search

def rank_configurations(grid_search):
    results_df = pd.DataFrame(grid_search.cv_results_).sort_values(by='rank_test_roc_auc', ascending=True)
    params_df = pd.json_normalize(results_df['params'])

    score_cols = [
        'rank_test_roc_auc',
        'mean_test_accuracy',
        'mean_test_precision',
        'mean_test_recall',
        'mean_test_f1',
        'mean_test_roc_auc',
        'mean_train_accuracy',
        'mean_train_precision',
        'mean_train_recall',
        'mean_train_f1',
        'mean_train_roc_auc'
]

    summary = pd.concat([results_df[score_cols], params_df], axis=1).sort_values(by='rank_test_roc_auc')

    return summary

if __name__ == "__main__":
    configurations, x_full, y_full, cross_validation = hyperparam_setup()
    grid_search = random_forest_classifier(configurations, x_full, y_full, cross_validation)

    joblib.dump(grid_search, config.MODELS_DIR / "rf_grid_search.joblib")

    summary = rank_configurations(grid_search)
    print(summary.head(5).to_string(index=False))

    tuning = summary.copy()
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        tuning = tuning.rename(columns={
            'mean_train_' + metric: 'train_' + metric,
            'mean_test_' + metric: 'val_' + metric
        })

    tuning.to_csv(config.RF_TUNING_FILE, index=False)
    joblib.dump(grid_search.best_estimator_, config.RF_MODEL_FILE)