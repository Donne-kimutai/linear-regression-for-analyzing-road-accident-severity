
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

np.random.seed(42)
data = {
    'Speed': np.random.randint(20, 120, 100),             # vehicle speed (km/h)
    'Weather': np.random.randint(1, 5, 100),              # 1-clear, 2-rain, 3-fog, 4-storm
    'Road_Type': np.random.randint(1, 3, 100),            # 1-urban, 2-rural
    'Vehicle_Age': np.random.randint(1, 15, 100),         # vehicle age in years
    'Driver_Experience': np.random.randint(1, 20, 100),   # driver experience in years
    'Severity': np.random.randint(1, 5, 100)              # 1-minor to 4-fatal
}

df = pd.DataFrame(data)
print("Sample Data:")
print(df.head())

X = df[['Speed', 'Weather', 'Road_Type', 'Vehicle_Age', 'Driver_Experience']]  
y = df['Severity']  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R-squared Score: {r2:.2f}")


joblib.dump(model, "accident_severity_model.pkl")
print("\nModel saved successfully as 'accident_severity_model.pkl'")

hypothetical_case = pd.DataFrame({
    'Speed': [90],
    'Weather': [2],
    'Road_Type': [2],
    'Vehicle_Age': [5],
    'Driver_Experience': [3]
})

predicted_severity = model.predict(hypothetical_case)
print("\nPredicted Accident Severity for Hypothetical Case:")
print(predicted_severity[0])
