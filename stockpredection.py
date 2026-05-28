import yfinance as yf
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Download stock data
data = yf.download("TCS.NS", start="2020-01-01")

# Keep required columns
data = data[["Close", "Volume"]]

# Feature Engineering
data["Return"] = data["Close"].pct_change()
data["MA5"] = data["Close"].rolling(5).mean()
data["MA20"] = data["Close"].rolling(20).mean()

# Target variable
data["Target"] = (data["Close"].shift(-1) > data["Close"]).astype(int)

# Remove NaN rows
data.dropna(inplace=True)

# Features and labels
X = data[["Return", "MA5", "MA20", "Volume"]]
y = data["Target"]

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, shuffle=False
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Accuracy
pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, pred))

# ----------------------------
# Predict for a specific date
# ----------------------------

future_date = input("Enter future date (YYYY-MM-DD): ")

# Get latest available row
latest_data = X.iloc[-1:]

# Predict
prediction = model.predict(latest_data)[0]

# Output
if prediction == 1:
    print(f"Prediction for {future_date}: STOCK MAY GO UP 📈")
else:
    print(f"Prediction for {future_date}: STOCK MAY GO DOWN 📉")