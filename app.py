import joblib
import numpy as np
from flask import Flask, request, render_template

# Define file paths for the pre-trained model and imputer
MODEL_FILE = 'rf_model.joblib'
IMPUTER_FILE = 'imputer.joblib'

# Load the pre-trained model and imputer
try:
    rf_model = joblib.load(MODEL_FILE)
    fill_0 = joblib.load(IMPUTER_FILE)
    print("Model and imputer loaded successfully. Starting web server...")
except FileNotFoundError:
    print("Error: Model files not found. Please run model.py first to train and save the model.")
    exit()

# Flask app
app = Flask(__name__)

# Feature names for the input form
feature_col_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
                     'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age']

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = [float(request.form[col]) for col in feature_col_names]
        X_new = fill_0.transform(np.array(data).reshape(1, -1))
        prediction = rf_model.predict(X_new)[0]
        result = "Diabetic" if prediction == 1 else "Not Diabetic"
        return render_template('result.html', prediction_result=result)
    except ValueError:
        return "Invalid input. Please enter numerical values.", 400

if __name__ == "__main__":
    app.run(debug=True)
