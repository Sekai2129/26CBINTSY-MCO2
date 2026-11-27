import joblib
import config
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, GridSearchCV, PredefinedSplit
from sklearn.ensemble import RandomForestClassifier

N_ESTIMATORS = [100, 200, 300]
MAX_DEPTH = [None, 5, 10, 20]
MIN_SAMPLES_SPLIT = [2, 5, 10]
MIN_SAMPLES_LEAF = [1, 2, 4]
MAX_FEATURES = ['sqrt', 'log2']
CLASS_WEIGHT = [None, 'balanced']
RANDOM_STATE = 20
TARGET_COLUMN = "blue_wins"

# code is for review

def hyperparam_setup():
    training_df = pd.read_csv(config.TRAIN_FILE)
    validation_df = pd.read_csv(config.VALIDATION_FILE)

    x_training = training_df[['side', 'blue_first_pick', 'patch',
                            'blue_pick1', 'blue_pick2', 'blue_pick3', 'blue_pick4', 'blue_pick5',
                            'red_pick1', 'red_pick2', 'red_pick3', 'red_pick4', 'red_pick5',
                            'blue_ban1', 'blue_ban2', 'blue_ban3', 'blue_ban4', 'blue_ban5',
                            'red_ban1', 'red_ban2', 'red_ban3', 'red_ban4', 'red_ban5']]
    y_training = training_df[TARGET_COLUMN]
    x_validation = validation_df[['side', 'blue_first_pick', 'patch',
                            'blue_pick1', 'blue_pick2', 'blue_pick3', 'blue_pick4', 'blue_pick5',
                            'red_pick1', 'red_pick2', 'red_pick3', 'red_pick4', 'red_pick5',
                            'blue_ban1', 'blue_ban2', 'blue_ban3', 'blue_ban4', 'blue_ban5',
                            'red_ban1', 'red_ban2', 'red_ban3', 'red_ban4', 'red_ban5']]
    y_validation = validation_df[TARGET_COLUMN]

    x_full = pd.concat([x_training, x_validation], axis=0)
    y_full = pd.concat([y_training, y_validation], axis=0)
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
    configurations = list(ParameterGrid(param_grid))

    return configurations, x_full, y_full, cross_validation

def random_forest_classifier(configurations, x_full, y_full, cross_validation):
    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        param_grid=configurations,
        scoring={
            "accuracy": "accuracy",
            "precision": "precision_weighted",
            "recall": "recall_weighted",
            "f1": "f1_weighted",
            "roc_auc": "roc_auc_ovr_weighted"
        },
        cv=cross_validation,
        n_jobs=-1,
        refit="f1",
        verbose=2,
        return_train_score=False
    )
    grid_search.fit(x_full, y_full)

    return grid_search

def rank_configurations(grid_search):
    results_df = pd.DataFrame(grid_search.cv_results_).sort_values(by='rank_test_score', ascending=True)
    params_df = pd.json_normalize(results_df['params'])

    score_cols = [
        'rank_test_f1',
        'mean_test_accuracy', 
        'mean_test_precision', 
        'mean_test_recall',
        'mean_test_f1', 
        'mean_test_roc_auc'
    ]

    summary = pd.concat([results_df[score_cols], params_df], axis=1).sort_values(by='rank_test_f1')

    return summary