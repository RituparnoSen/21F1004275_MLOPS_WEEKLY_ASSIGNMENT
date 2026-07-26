from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("artifacts/model.pkl")


@app.route("/")
def home():
    return "IRIS Prediction API is running!"


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    features = pd.DataFrame([{
        "sepal length (cm)": data["sepal_length"],
        "sepal width (cm)": data["sepal_width"],
        "petal length (cm)": data["petal_length"],
        "petal width (cm)": data["petal_width"]
    }])

    prediction = model.predict(features)[0]

    return jsonify({
        "prediction": int(prediction)
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
