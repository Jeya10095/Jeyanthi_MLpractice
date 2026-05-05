import pandas as pd
from sklearn.model_selection import train_test_split
def load_data(path):
   return pd.read_csv(path)
def preprocess(df):
    X=df.drop("final_score",axis=1)
    y=df["final_score"]
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)
    return X_train,X_test,y_train,y_test
   
