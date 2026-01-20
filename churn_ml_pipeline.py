import pandas as pd
from sqlalchemy import create_engine
import urllib.parse

# 1. Standard Connection
raw_password = 'PasswoRd@1@#POSTGRE'
safe_password = urllib.parse.quote_plus(raw_password)
engine = create_engine(f'postgresql://postgres:{safe_password}@localhost:5432/Churn_db')
df = pd.read_sql('SELECT * FROM telecom_churn', engine)

# 2. Fix the "Number" columns first
# This ensures they don't get turned into thousands of dummy columns
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce').fillna(0)
df['MonthlyCharges'] = pd.to_numeric(df['MonthlyCharges'], errors='coerce')

# 3. Drop ID and convert Churn to 1/0
df_model = df.drop('customerID', axis=1)
df_model['Churn'] = df_model['Churn'].map({'Yes': 1, 'No': 0})

# 4. Correct Encoding
# Only encode the text columns, leave the numbers alone!
df_final = pd.get_dummies(df_model)

print("--- Data Preprocessing FIXED ---")
print(f"Correct Encoded columns: {len(df_final.columns)}") 

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

X = df_final.drop('Churn', axis=1)
y = df_final['Churn']

# 1. Split into Train (80%) and Test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Initialize the Model (Random Forest is great for Churn prediction)
model = RandomForestClassifier(n_estimators=100, random_state=42)

# 3. Train the model
print("\nTraining the model... please wait...")
model.fit(X_train, y_train)

# 4. Make predictions on the Test set
predictions = model.predict(X_test)

# 5. Check the Accuracy
accuracy = accuracy_score(y_test, predictions)
print(f"--- Model Training Complete ---")
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Create a dataframe with the Customer IDs and their Churn Predictions
results = pd.DataFrame({
    'Actual_Churn': y_test,
    'Predicted_Churn': predictions
})

# Push these results to a NEW table in SQL for Power BI
results.to_sql('model_results', engine, index=False, if_exists='replace')
print("Predictions saved to SQL table: 'model_results'")

from sklearn.metrics import confusion_matrix, classification_report

print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, predictions))

print("\n--- Detailed Report ---")
print(classification_report(y_test, predictions))

# 1. Create the results dataframe with IDs included
results = pd.DataFrame({
    'customerID': df.loc[y_test.index, 'customerID'].values,
    'Actual_Churn': y_test.values,
    'Predicted_Churn': predictions
})

# 2. Overwrite the table in SQL
results.to_sql('model_results', engine, index=False, if_exists='replace')
print("Master table updated with Customer IDs!")