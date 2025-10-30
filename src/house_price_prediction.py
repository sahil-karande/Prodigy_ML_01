# House Price Prediction using Linear Regression
# Dataset: pricehouse.csv
# Author: Sahil Karande

# ------------------ Import Libraries ------------------
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ------------------ Step 1: Load Dataset ------------------
# Get current script directory
current_dir = os.path.dirname(os.path.abspath(__file__))

# Build absolute path to CSV (works on any OS)
data_path = os.path.join(current_dir, '..', 'data', 'pricehouse.csv')

# Check if the file exists
if not os.path.exists(data_path):
    raise FileNotFoundError(f"❌ Dataset not found at {data_path}\n"
                            f"Please make sure pricehouse.csv is inside the data/ folder.")

# Load dataset
data = pd.read_csv(data_path)
print("✅ Dataset Loaded Successfully!\n")
print(data.head())
print("\nDataset Info:\n")
print(data.info())

# ------------------ Step 1.5: USD to INR Conversion ------------------
usd_to_inr = 83  # 1 USD ≈ 83 INR

# ------------------ Step 2: Select Features & Target ------------------
X = data[['Avg. Area Income',
          'Avg. Area House Age',
          'Avg. Area Number of Rooms',
          'Avg. Area Number of Bedrooms',
          'Area Population']]

y = data['Price']  # Keep in USD for training

# ------------------ Step 3: Split Data ------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ------------------ Step 4: Train Linear Regression ------------------
model = LinearRegression()
model.fit(X_train, y_train)
print("\n✅ Model Training Completed!")

# ------------------ Step 5: Make Predictions ------------------
y_pred = model.predict(X_test)

# ------------------ Step 6: Evaluate Model ------------------
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print("\n📊 Model Evaluation Results:")
print(f"Mean Squared Error (MSE) in USD: {mse:,.2f}")
print(f"Mean Squared Error (MSE) in INR: {mean_squared_error(y_test*usd_to_inr, y_pred*usd_to_inr):,.2f}")
print(f"R² Score: {r2:.4f}")

# ------------------ Step 7: Feature Coefficients ------------------
coeff_df = pd.DataFrame(model.coef_, X.columns, columns=['Coefficient'])
print("\n📈 Feature Coefficients:")
print(coeff_df)

# ------------------ Step 8: Visualization ------------------
plt.figure(figsize=(8,6))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='blue', label='USD')
sns.scatterplot(x=y_test*usd_to_inr, y=y_pred*usd_to_inr, alpha=0.6, color='green', label='INR')
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices (USD & INR)")
plt.legend()
plt.grid(True)
plt.show()

# ------------------ Step 9: Interactive User Prediction ------------------
print("\n🏠 Let's Predict a House Price!")

try:
    income = float(input("Enter Average Area Income ($): "))
    house_age = float(input("Enter Average Area House Age: "))
    rooms = float(input("Enter Average Area Number of Rooms: "))
    bedrooms = float(input("Enter Average Area Number of Bedrooms: "))
    population = float(input("Enter Area Population: "))

    user_data = np.array([[income, house_age, rooms, bedrooms, population]])
    predicted_price_usd = model.predict(user_data)[0]
    predicted_price_inr = predicted_price_usd * usd_to_inr

    print(f"\n💰 Estimated House Price: ${predicted_price_usd:,.2f} (USD)")
    print(f"💰 Estimated House Price: ₹{predicted_price_inr:,.2f} (INR)")

except Exception as e:
    print("⚠️ Invalid input! Please enter numeric values only.")
    print("Error:", e)
