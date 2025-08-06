import pandas as pd
import numpy as np


def handel_nan_numerical_values(df):

    print("Handling 'Numerical NaN' Values")
    df["LoanAmount"]=df["LoanAmount"].fillna(np.mean(df["LoanAmount"]))
    df["Credit_History"] = df["Credit_History"].fillna(df["Credit_History"].mode()[0])
    df["Loan_Amount_Term"] = df["Loan_Amount_Term"].fillna(df["Loan_Amount_Term"].mode()[0])

    return df

def handel_nan_catogorical_values(df):
    for feature in ['Gender', 'Married', 'Dependents', 'Self_Employed']:
        df[feature]=df[feature].fillna(df[feature].mode()[0])

    return df

def featureEncoding(df):

    print("Feature Engineering Started")
    df["Gender"]=np.where(df["Gender"]=="Male",1,0)
    df["Married"]=np.where(df["Married"]=="Yes",1,0)
    df["Dependents"]=np.where(df["Dependents"]=="3+",3,df["Dependents"])
    df["Dependents"]=pd.to_numeric(df["Dependents"])
    df["Self_Employed"]=np.where(df["Self_Employed"]=="Yes",1,0)
    df["Education"]=np.where(df["Education"]=="Graduate",1,0)
    map={"Semiurban":2,"Rural":1,"Urban":3}
    df["Property_Area"]=df["Property_Area"].map(map)

    return df


def featureEengineering(df):
    df=df.drop("Loan_ID",axis=1)
    return df

def dataPreeprocessing(df):
    stpe_one=handel_nan_numerical_values(df)
    print("step 1")
    step_two=handel_nan_catogorical_values(stpe_one)
    print("step 2")
    step_three=featureEncoding(step_two)
    print("step 3")
    step_four= featureEengineering(step_three)
  
    return step_four

def YEncoding(y,file_name):
    y=np.where(y=="Y",1,0)
    y=pd.DataFrame(y)
    y.to_csv("data/cleaned_data/{}".format(file_name),index=False)


def save_tarning_data(df,file_name):# This should save the data in the cleaned_data folder for training models
    df=dataPreeprocessing(df)
    df.to_csv("data/cleaned_data/{}".format(file_name),index=False)

