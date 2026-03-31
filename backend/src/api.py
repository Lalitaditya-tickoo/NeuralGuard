"""
NeuralGuard - Flask API for threat detection
Author: Lalitaditya Tickoo
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import json
import os

app = Flask(__name__)
CORS(app)

model = joblib.load('backend/models/model.joblib')
scaler = joblib.load('backend/models/scaler.joblib')
le = joblib.load('backend/models/label_encoder.joblib')
feature_names = joblib.load('backend/models/feature_names.joblib')

with open('backend/models/metrics.json', 'r') as f:
    metrics = json.load(f)

@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    features = [data.get(f, 0) for f in feature_names]
    features_scaled = scaler.transform([features])
    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]
    
    label = le.inverse_transform([prediction])[0]
    threat_level = 'Safe' if label == 'Normal' else 'Critical' if label in ['DDoS', 'Malware'] else 'Warning'
    
    return jsonify({
        'prediction': label,
        'threat_level': threat_level,
        'confidence': float(max(probabilities)) * 100,
        'probabilities': {le.inverse_transform([i])[0]: float(p) * 100 for i, p in enumerate(probabilities)}
    })

@app.route('/api/metrics', methods=['GET'])
def get_metrics():
    return jsonify(metrics)

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({'status': 'running', 'model': metrics['best_model']})

if __name__ == '__main__':
    app.run(debug=True, port=5000)