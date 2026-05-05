import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from data_preprocessing import load_data,preprocess
import pandas as pd
df=load_data("data/raw/student_scores.csv")
#preprocess
X_train,X_test,y_train,y_test=preprocess(df)
#mlflow experiment
#mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("student-score")
with mlflow.start_run():
    model=LinearRegression()
    model.fit(X_train,y_train)
    score=model.score(X_test,y_test)
    mlflow.log_param("model","LinearRegression")
    mlflow.log_metric("r2_score",score)
    mlflow.sklearn.log_model(model,"model")
    print("model trained")
    print("r2score",score)