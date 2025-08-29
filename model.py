# model.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

print("--- Starting Model Training Script ---")

# 1. Load Dataset
try:
    data = pd.read_csv('healthcare-dataset-stroke-data.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("FATAL ERROR: 'healthcare-dataset-stroke-data.csv' not found. Please make sure it is in the 'stokr predicationo project' folder.")
    exit()

# 2. Preprocess Data
data = data.drop('id', axis=1)
data['bmi'].fillna(data['bmi'].mean(), inplace=True)
data = data[data['gender'] != 'Other']
data = pd.get_dummies(data, columns=['gender', 'ever_married', 'work_type', 'Residence_type', 'smoking_status'], drop_first=True)
print("Data preprocessing complete.")

# 3. Split Data for Training and Testing
X = data.drop('stroke', axis=1) # All columns except the one we want to predict
y = data['stroke'] # The column we want to predict

# Split data: 80% for training, 20% for testing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Train the Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train) # The model learns from the training data
print("Model training complete.")

# 5. Test the Model
predictions = model.predict(X_test) # Make predictions on the unseen test data
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy on Test Data: {accuracy * 100:.2f}%")

# 6. Save the Trained Model and Columns
joblib.dump(model, 'stroke_model.pkl')
joblib.dump(X.columns, 'model_columns.pkl')

print("Model and columns have been saved as 'stroke_model.pkl' and 'model_columns.pkl'.")
print("--- Script Finished ---")