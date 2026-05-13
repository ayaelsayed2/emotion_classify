from flask import Flask, request, jsonify, render_template
import joblib
import os

app = Flask(__name__)

model_path = 'emotion_model.pkl'
if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    print("❌ Error: emotion_model.pkl NOT FOUND! Run train_model.py first.")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        user_text = data.get('comment', '')
        
        if not user_text:
            return jsonify({'error': 'Please type something!'}), 400
        
        prediction = model.predict([user_text])[0]
        
        return jsonify({'emotion': prediction})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)