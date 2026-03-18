from flask import Flask, request, jsonify, send_from_directory
import joblib
import numpy as np

app = Flask(__name__)

# Load trained Random Forest model and scaler
model = joblib.load("anemia_rf_model.pkl")
scaler = joblib.load("scaler.pkl")


def risk_level(prob):
    if prob < 30:
        return "Low Risk"
    elif prob < 70:
        return "Moderate Risk, better to see a Doctor"
    else:
        return "High Risk, See a Doctor Immediately"


@app.route("/")
def serve_frontend():
    return send_from_directory(".", "index.html")


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    try:
        features = np.array([
            data["Gender"],
            data["Age"],
            data["Hb"],
            data["RBC"],
            data["PCV"],
            data["MCV"],
            data["MCH"],
            data["MCHC"]
        ], dtype=float).reshape(1, -1)

        # Apply scaling before prediction
        features_scaled = scaler.transform(features)

        prediction = model.predict(features_scaled)[0]
        prob = model.predict_proba(features_scaled)[0][1] * 100
        risk = risk_level(prob)

        return jsonify({
            "prediction": "Anemia" if prediction == 1 else "Normal",
            "risk_percentage": round(prob, 2),
            "risk_level": risk
        })

    except (KeyError, TypeError, ValueError) as e:
        return jsonify({"error": f"Invalid input data: {str(e)}"}), 400


if __name__ == "__main__":
    app.run(debug=True)