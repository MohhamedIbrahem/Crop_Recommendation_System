from flask import Flask, request, render_template
import numpy as np
import pandas as pd
import pickle
import os

# ==========================
# Load Model & Scalers
# ==========================

BASE_DIR = os.path.dirname(__file__)

model_path = os.path.join(BASE_DIR, 'model.pkl')
sc_path = os.path.join(BASE_DIR, 'standscaler.pkl')
mx_path = os.path.join(BASE_DIR, 'minmaxscaler.pkl')

model = pickle.load(open(model_path, 'rb'))
sc = pickle.load(open(sc_path, 'rb'))
mx = pickle.load(open(mx_path, 'rb'))

# ==========================
# Flask App
# ==========================

app = Flask(__name__)

# Crop Mapping
crop_dict = {
    1: "Rice",
    2: "Maize",
    3: "Chickpea",
    4: "Kidneybeans",
    5: "Pigeonpeas",
    6: "Mothbeans",
    7: "Mungbean",
    8: "Blackgram",
    9: "Lentil",
    10: "Pomegranate",
    11: "Banana",
    12: "Mango",
    13: "Grapes",
    14: "Watermelon",
    15: "Muskmelon",
    16: "Apple",
    17: "Orange",
    18: "Papaya",
    19: "Coconut",
    20: "Cotton",
    21: "Jute",
    22: "Coffee"
}


@app.route('/')
def index():
    return render_template("index.html")


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # ==========================
        # Get Form Data
        # ==========================

        N = float(request.form['Nitrogen'])
        P = float(request.form['Phosporus'])
        K = float(request.form['Potassium'])
        temp = float(request.form['Temperature'])
        humidity = float(request.form['Humidity'])
        ph = float(request.form['pH'])
        rainfall = float(request.form['Rainfall'])

        # ==========================
        # Create DataFrame
        # ==========================

        single_pred = pd.DataFrame([{
            'N': N,
            'P': P,
            'K': K,
            'temperature': temp,
            'humidity': humidity,
            'ph': ph,
            'rainfall': rainfall
        }])

        # ==========================
        # Apply Same Preprocessing
        # ==========================

        mx_features = mx.transform(single_pred)
        sc_mx_features = sc.transform(mx_features)

        # ==========================
        # Prediction
        # ==========================

        prediction = model.predict(sc_mx_features)[0]

        crop = crop_dict.get(
            int(prediction),
            "Unknown Crop"
        )

        result = f"{crop} is the best crop to be cultivated right there"

        return render_template(
            'index.html',
            result=result
        )

    except Exception as e:
        return render_template(
            'index.html',
            result=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)