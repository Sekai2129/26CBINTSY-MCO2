# import dataset

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

N_ESTIMATORS = 100
MAX_DEPTH = 5
MIN_SAMPLES_SPLIT = 2
MIN_SAMPLES_LEAF = 1
MAX_FEATURES = None
CLASS_WEIGHT = None

df = pd.read_csv('game_features.csv', encoding = 'latin-1')
df.head()

df.drop()
x = df.iloc[]
y = df.iloc[]

x_train, x_test, y_train, y_test = train_test_split(x, y, random_state=17, test_size=0.2)

rf = RandomForestClassifier(
    n_estimators=N_ESTIMATORS,
    max_depth=MAX_DEPTH,
    min_samples_split=MIN_SAMPLES_SPLIT,
    min_samples_leaf=MIN_SAMPLES_LEAF,
    max_features=MAX_FEATURES
    class_weight=CLASS_WEIGHT
)
rf.fit(x_train, y_train)

y_pred = rf.predict(x_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_pred)
classification_rep = classification_report(y_test, y_pred)

# classification_report(y_test, y_pred)

features = pd.DataFrame(rf.feature_importances_, index = x.columns)
features.head(15)


# def rank_configurations():
    


