import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

DATA_FILE="car_price_practice_dataset.csv"
TARGET="Price_Lakh"

df=pd.read_csv(DATA_FILE)
df=df.drop_duplicates()
df=df.dropna(subset=[TARGET])

X=df.drop(columns=[TARGET])
y=df[TARGET]

categorical_cols=X.select_dtypes(include=["object","category","bool"]).columns.tolist()
numerical_cols=X.select_dtypes(include="number").columns.tolist()

numeric_process=Pipeline(steps=[("imputer",SimpleImputer(strategy="median"))])
categorical_process=Pipeline(steps=[
    ("imputer",SimpleImputer(strategy="most_frequent")),
    ("encoder",OneHotEncoder(handle_unknown="ignore"))
])
preprocessor=ColumnTransformer(transformers=[
    ("numeric",numeric_process,numerical_cols),
    ("categorical",categorical_process,categorical_cols)
])

model=Pipeline(steps=[
    ("preprocessing",preprocessor),
    ("regressor",RandomForestRegressor(
        n_estimators=250,max_depth=10,min_samples_leaf=3,random_state=42
    ))
])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model.fit(X_train,y_train)
pred=model.predict(X_test)

print("Training completed!")
print("MAE:",round(mean_absolute_error(y_test,pred),2))
print("RMSE:",round(np.sqrt(mean_squared_error(y_test,pred)),2))
print("R2:",round(r2_score(y_test,pred),4))

joblib.dump(model,"car_price_model.pkl")
print("Saved car_price_model.pkl")
