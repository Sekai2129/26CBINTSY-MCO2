import config
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, PredefinedSplit

import pandas as pd
import numpy as np
import data_preprocessing as dp
import config
import joblib

#load training and validation datasets
x_training, y_training, x_valid, y_valid, x_test, y_test = dp.load_prepared_data('lr') 

#combine training and validation for hyperparameter tuning
x_combined = np.concatenate([x_training, x_valid])
y_combined = np.concatenate([y_training, y_valid])

test_fold = np.concatenate([np.full(len(x_training), -1), np.zeros(len(x_valid))])
cross_validation = PredefinedSplit(test_fold)

#set c values from 10^-3 to 10^3
c_vals = np.logspace(-3,3,7)

#initialize logistic regression model with max iterations of 500
model = LogisticRegression(max_iter=500)

#grid of parameters to be used for gridsearchcv
param_grid = [
    {'l1_ratio': [0], 'solver': ['lbfgs', 'liblinear', 'newton-cg', 'newton-cholesky'#, 'sag', 'saga'
                                 ], 'C': c_vals},
    {'l1_ratio': [1], 'solver': ['liblinear'#, 'saga'
                                 ], 'C': c_vals},
    #{'l1_ratio': [0.2, 0.5, 0.8], 'solver': ['saga'], 'C': c_vals},
    {'l1_ratio': [0], 'solver': ['lbfgs', 'newton-cg', 'newton-cholesky'#, 'sag', 'saga'
                                 ], 'C': [np.inf]}
]

#initialize gridsearch
#selects model with best f1 score
gridsearch = GridSearchCV(estimator=model, param_grid=param_grid, cv=cross_validation, verbose = 3, scoring = ['accuracy','precision', 'recall', 'f1', 'roc_auc'], refit='roc_auc', n_jobs = -1, return_train_score = True)
gridsearch.fit(x_combined,y_combined)

results = pd.DataFrame(gridsearch.cv_results_)
params_df = pd.json_normalize(results['params'])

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
    'mean_train_roc_auc',
    'mean_fit_time'
]

#print performance of each configuration
#ranked by roc_auc score
summary = pd.concat([results[score_cols], params_df], axis=1).sort_values(by='rank_test_roc_auc')
print(summary.to_string(index=False))

#save the tuning results for model_evaluation.py
tuning = summary.copy()
for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
    tuning = tuning.rename(columns={'mean_train_' + metric: 'train_' + metric, 'mean_test_' + metric: 'val_' + metric})
tuning.to_csv(config.LR_TUNING_FILE, index=False)

#save best logistic regression model
joblib.dump(gridsearch.best_estimator_, config.LR_MODEL_FILE)
