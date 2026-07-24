from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle

app = Flask(__name__)

# Load model
model = pickle.load(open("customer_churn_prediction_model.sav", "rb"))

# Load feature columns
model_columns = pickle.load(open("model_columns.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    df = pd.DataFrame([data])

    # Create tenure group
    tenure = df.loc[0, "tenure"]

    if tenure <= 12:
        group = "1 - 12"
    elif tenure <= 24:
        group = "13 - 24"
    elif tenure <= 36:
        group = "25 - 36"
    elif tenure <= 48:
        group = "37 - 48"
    elif tenure <= 60:
        group = "49 - 60"
    else:
        group = "61 - 72"

    df["tenure_group"] = group

    # Remove tenure
    df.drop("tenure", axis=1, inplace=True)

    # One-hot encoding
    df = pd.get_dummies(df)

    # Match training columns
    df = df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(df)[0]

    result = "Likely to Churn" if prediction == 1 else "Not Likely to Churn"

    return jsonify({"prediction": result})

if __name__ == "__main__":
    app.run(debug=True)