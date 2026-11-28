
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error


# 1. Read the dataset
data = pd.read_csv(
    "SeoulBikeData.csv",
    encoding="ISO-8859-1"
)

# 2. Select input data and target data
X = data.drop(
    columns=["Date", "Rented Bike Count"]
)

y = data["Rented Bike Count"]

# 3. Change text data into numbers
X = pd.get_dummies(X)

# 4. Divide the data into training data and test data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# 5. Create and train the model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# 6. Test the model
predictions = model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("Model Evaluation")
print("R-squared:", round(r2, 3))
print("Mean Absolute Error:", round(mae, 2))

# 7. Save the model and column names
joblib.dump(
    {"model": model, "columns": X.columns.tolist()},
    "model.joblib"
)

print("Model training completed.")
