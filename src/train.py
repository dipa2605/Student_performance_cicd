import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load the dataset

df=pd.read_csv("data/student_data.csv")

# features
x=df[
    [
        "study_hours",
        "attendance",
        "previous_score"
    ]
]
# Target
y=df["result"]

# split the data
x_train,x_test,y_train,y_test=train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)

# create the model
model=LogisticRegression()

# train the model
model.fit(x_train,y_train)

y_pred=model.predict(x_test)

# Accuracy
accuracy=accuracy_score(
    y_test,
    y_pred
)

print("Model Accuracy:",accuracy)

# save model
joblib.dump(
    model,
    "model/model.pk1"
)

print("Saved Successfully")