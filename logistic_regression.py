from flask import config
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV

import pandas as pd
import numpy as np
import config
import joblib
import data_preprocessing as dp

#load training and validation datasets
x_training, y_training, x_valid, y_valid, x_test, y_test = dp.load_prepared_data('lr') 

#combine training and validation for hyperparameter tuning
x_combined = np.concatenate([x_training, x_valid])
y_combined = np.concatenate([y_training, y_valid])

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
    {'l1_ratio': [np.inf], 'solver': ['lbfgs', 'newton-cg', 'newton-cholesky'#, 'sag', 'saga'
                                      ]}
]

#initialize gridsearch
#selects model with best f1 score
gridsearch = GridSearchCV(estimator=model, param_grid=param_grid, cv=5, verbose = 3, scoring = ['accuracy','precision', 'recall', 'f1', 'roc_auc'], refit='f1', n_jobs = -1)
gridsearch.fit(x_combined,y_combined)

results = pd.DataFrame(gridsearch.cv_results_)
params_df = pd.json_normalize(results['params'])

score_cols = [
    'rank_test_f1',
    'mean_test_accuracy',
    'mean_test_precision',
    'mean_test_recall',
    'mean_test_f1',
    'mean_test_roc_auc',
    'mean_fit_time'
]

#print performance of each configuration
#ranked by f1 score
summary = pd.concat([results[score_cols], params_df], axis=1).sort_values(by='rank_test_f1')
print(summary.to_string(index=False))

#save best logistic regression model
joblib.dump(gridsearch.best_estimator_, config.LR_MODEL_FILE)
