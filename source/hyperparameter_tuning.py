import mlflow.sklearn
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score,f1_score,precision_score,recall_score
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier

x_train=pd.read_csv("data/cleaned_data/x_train.csv")
x_test=pd.read_csv("data/cleaned_data/x_test.csv")
y_train=pd.read_csv("data/cleaned_data/y_train.csv")
y_test=pd.read_csv("data/cleaned_data/y_test.csv")

param_grid = {
    "penalty": ["l2", "none"],
    "C": [0.01, 0.1, 1, 10],
    "solver": ["lbfgs", "saga"],
    "max_iter": [100, 200, 300]
}


grid_search=GridSearchCV(estimator=LogisticRegression(),
                   param_grid=param_grid,
                   scoring="accuracy",
                   cv=10,
                   verbose=2,
                   n_jobs=-1)

grid_search.fit(x_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best accuracy score:", grid_search.best_score_)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)
precision=precision_score(y_test,y_pred)
recall=recall_score(y_test,y_pred)
f1=f1_score(y_test,y_pred)

from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred))

mlflow.set_experiment("model_seletion")
with mlflow.start_run(run_name="tuned_logisticRegression_model"):
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_metric("accuracy",accuracy)
    mlflow.log_metric("precision",precision)
    mlflow.log_metric("recall",recall)
    mlflow.log_metric("f1",f1)

    mlflow.sklearn.log_model(sk_model=best_model,artifact_path="logisticregression")


'''param_grid = {
    'n_estimators': [25,50,75,100,125,150,200],
    'max_depth': [3,6,8,9, 10, None],
    'min_samples_split': [2,3,5,6],
    'min_samples_leaf': [1,2,3,4,5,6],
    'max_features': ['sqrt', 'log2'],
    'bootstrap': [True, False]
}
grid_search=GridSearchCV(RandomForestClassifier(),
             param_grid=param_grid,
             scoring="accuracy",
             cv=10,
             verbose=2,
             n_jobs=-1
             )
grid_search.fit(x_train, y_train)

print("Best parameters:", grid_search.best_params_)
print("Best accuracy score:", grid_search.best_score_)

best_model = grid_search.best_estimator_
y_pred = best_model.predict(x_test)
accuracy=accuracy_score(y_test,y_pred)
precision=precision_score(y_test,y_pred)
recall=recall_score(y_test,y_pred)
f1=f1_score(y_test,y_pred)

mlflow.set_experiment("model_seletion")
with mlflow.start_run(run_name="tuned_RandomForest_model"):
    mlflow.log_params(grid_search.best_params_)
    mlflow.log_metric("accuracy",accuracy)
    mlflow.log_metric("precision",precision)
    mlflow.log_metric("recall",recall)
    mlflow.log_metric("f1",f1)

    mlflow.sklearn.log_model(sk_model=best_model,artifact_path="random_forest")
'''
