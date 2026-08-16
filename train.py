import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data = pd.read_csv("../dataset/house_data.csv")

data

data.head()
data.info()
data.describe()

plt.scatter(
    data["area"],
    data["price"]
)
plt.xlabel("Area")
plt.ylabel("Price")
plt.show()

X= data[["area","bedrooms","bathrooms"]]
y = data["price"]

X
y

from sklearn.model_selection import train_test_split #training and testing the model using linear regression

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

from sklearn.linear_model import LinearRegression

model = LinearRegression()

model.fit(X_train, y_train)

new_house = pd.DataFrame(
    [[2000,3,2]],
    columns=["area","bedrooms","bathrooms"]
)
prediction = model.predict(new_house)
prediction

import joblib
joblib.dump(model, "../model/house_model.pkl")


