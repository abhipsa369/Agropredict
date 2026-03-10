from flask import Flask, render_template, request

import numpy as np

app = Flask(__name__)


import joblib
model = joblib.load("crop_model (1).pkl")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        
        n = float(request.form.get('N'))
        p = float(request.form.get('P'))
        k = float(request.form.get('K'))
        temp = float(request.form.get('temperature'))
        hum = float(request.form.get('humidity'))
        ph = float(request.form.get('ph'))
        rain = float(request.form.get('rainfall'))

        
        feature_list = [n, p, k, temp, hum, ph, rain]
        single_pred = np.array(feature_list).reshape(1, -1)
        
        prediction = model.predict(single_pred)
        
        
        return render_template('index.html', prediction_text=f'The best crop for your land is: {prediction[0]}')
    
    except Exception as e:
        return render_template('index.html', prediction_text=f'Error: {str(e)}')

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=10000)