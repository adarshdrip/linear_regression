from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("model/house_model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    area = request.form["area"]
    bedrooms = request.form["bedrooms"]
    bathrooms = request.form["bathrooms"]

    input_data = pd.DataFrame(
        [[area, bedrooms, bathrooms]],
        columns=["area", "bedrooms", "bathrooms"]
    )

    prediction = model.predict(input_data)

    price = round(prediction[0], 2)

    return render_template(
        "index.html",
        prediction=price
    )


if __name__ == "__main__":
    app.run(debug=True)