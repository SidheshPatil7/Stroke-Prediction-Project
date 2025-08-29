
from flask import Flask, request, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained model and the column names
try:
    model = joblib.load("stroke_model.pkl")
    model_columns = joblib.load("model_columns.pkl")
    print("Model and columns loaded successfully.")
except FileNotFoundError:
    print("FATAL ERROR: Model files not found. Please run model.py first to train and save the model.")
    exit()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get user input data from the form
    form_data = request.form.to_dict()
    
    # Convert numerical values from string to the correct type
    form_data['age'] = float(form_data['age'])
    form_data['hypertension'] = int(form_data['hypertension'])
    form_data['heart_disease'] = int(form_data['heart_disease'])
    form_data['avg_glucose_level'] = float(form_data['avg_glucose_level'])
    form_data['bmi'] = float(form_data['bmi'])

    # Create a DataFrame from the user input
    input_df = pd.DataFrame([form_data])
    
    # One-Hot Encode the categorical features
    input_df = pd.get_dummies(input_df)
    
    # Align the input DataFrame columns with the model's training columns
    # This adds any missing columns and fills them with 0
    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    # Make prediction
    prediction = model.predict(input_df)
    prediction_probability = model.predict_proba(input_df)[0][1] # Get probability of stroke

    # Create the result text
    if prediction[0] == 1:
        result_text = f"High risk of stroke. (Model's calculated probability: {prediction_probability*100:.2f}%)"
    else:
        result_text = f"Low risk of stroke. (Model's calculated probability of stroke: {prediction_probability*100:.2f}%)"

    # Send the result back to the webpage
    return render_template('index.html', prediction_text=result_text)

if __name__ == "__main__":
    app.run(debug=True)
