from flask import Flask, render_template, request
import numpy as np
import pickle

app = Flask(__name__)

# Load saved model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    tv = float(request.form["tv"])
    radio = float(request.form["radio"])
    newspaper = float(request.form["newspaper"])

    features = np.array([[tv, radio, newspaper]])
    prediction = model.predict(features)[0]

    return render_template(
        "index.html",
        prediction_text=f"Predicted Sales: {prediction:.2f}"
    )

if __name__ == "__main__":
    app.run(debug=True)
