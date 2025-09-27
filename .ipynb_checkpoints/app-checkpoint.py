from flask import Flask, request, jsonify
from joblib import load
import pandas as pd

# Initialize Flask app
app = Flask(__name__)

# Load trained model
model = load("house_price_prediction_1.joblib")

@app.route("/")
def home():
    return {"message": "House Price Prediction API is running!"}

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        df = pd.DataFrame([data])
        prediction = model.predict(df)[0]
        return jsonify({"predicted_price": float(prediction)})
    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
