import mlflow
import mlflow.sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score,recall_score,f1_score
import pandas as pd
# from data_preprocessing port dataPreeprocessing, save_tarning_data, YEncoding
x_train=pd.read_csv("data/cleaned_data/x_train.csv")
y_train=pd.read_csv("data/cleaned_data/y_train.csv")
x_test=pd.read_csv("data/cleaned_data/x_test.csv")
y_test=pd.read_csv("data/cleaned_data/y_test.csv")

#Logistic regression
lr_model=LogisticRegression()
lr_model.fit(x_train,y_train)
lr_predict=lr_model.predict(x_test)

#Random Forest
rfc_model=RandomForestClassifier()
rfc_model.fit(x_train,y_train)
rfc_predict=rfc_model.predict(x_test)

#SVC model
svc_model=SVC()
svc_model.fit(x_train,y_train)
scv_predict=svc_model.predict(x_test)


#xgm model
xgbc=XGBClassifier()
xgbc.fit(x_train,y_train)
xgbc_predict=xgbc.predict(x_test)


def metrics(y_test,y_pred):
    accuracy=accuracy_score(y_test,y_pred)
    precision=precision_score(y_test,y_pred)
    recall=recall_score(y_test,y_pred)
    f1=f1_score(y_test,y_pred)
    cl_metrics={
        "accuracy":accuracy,
        "precision":precision,
        "recall": recall,
        "f1":f1

    }
    return cl_metrics



mlflow.set_experiment("model_seletion")
with mlflow.start_run():
    mlflow.log_params(params=lr_model.get_params())
    mlflow.log_metrics(metrics(y_test,lr_predict))
    mlflow.sklearn.log_model(sk_model=lr_model, artifact_path="logistic_regression")

with mlflow.start_run():
    mlflow.log_params(params=rfc_model.get_params())
    mlflow.log_metrics(metrics(y_test,rfc_predict))
    mlflow.sklearn.log_model(rfc_model,artifact_path="random_forest")

with mlflow.start_run():
    mlflow.log_params(svc_model.get_params())
    mlflow.log_metrics(metrics(y_test,scv_predict))
    mlflow.sklearn.log_model(svc_model,artifact_path="SVC")

with mlflow.start_run():
    mlflow.log_params(xgbc.get_params())
    mlflow.log_metrics(metrics(y_test,xgbc_predict))
    mlflow.sklearn.log_model(xgbc,artifact_path="XGBOOST")

 
