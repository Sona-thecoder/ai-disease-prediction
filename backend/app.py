from flask import Flask, request, jsonify
from flask_cors import CORS
from ml.disease_predictor import predict_disease_response

app = Flask(__name__)
CORS(app)  # Enable CORS for all routes

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
   
    if not data or 'user_input' not in data:
        return jsonify({'error': 'No input provided'}), 400

    user_input = data['user_input']
    response = predict_disease_response(user_input)
    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True)
