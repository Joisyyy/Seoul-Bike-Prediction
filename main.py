
import pandas as pd
import joblib

# Load the trained model
saved_data = joblib.load("model.joblib")
model = saved_data["model"]
columns = saved_data["columns"]


# Predict bicycle rentals
def predict(hour, temperature, humidity, wind, visibility,
            dew, solar, rain, snow, season="Summer"):

    data = pd.DataFrame([{
        "Hour": hour,
        "Temperature(°C)": temperature,
        "Humidity(%)": humidity,
        "Wind speed (m/s)": wind,
        "Visibility (10m)": visibility,
        "Dew point temperature(°C)": dew,
        "Solar Radiation (MJ/m2)": solar,
        "Rainfall(mm)": rain,
        "Snowfall (cm)": snow,
        "Seasons": season,
        "Holiday": "No Holiday",
        "Functioning Day": "Yes"
    }])

    data = pd.get_dummies(data)
    data = data.reindex(columns=columns, fill_value=0)

    result = model.predict(data)
    return round(result[0])


# Function 1: Predict rentals
def function1():
    hour = int(input("Hour (0-23): "))
    temperature = float(input("Temperature (°C): "))
    humidity = float(input("Humidity (%): "))
    wind = float(input("Wind speed (m/s): "))
    visibility = int(input("Visibility (10m): "))
    dew = float(input("Dew point temperature (°C): "))
    solar = float(input("Solar Radiation (MJ/m2): "))
    rain = float(input("Rainfall (mm): "))
    snow = float(input("Snowfall (cm): "))
    season = input("Season (Spring/Summer/Autumn/Winter): ")

    result = predict(hour, temperature, humidity, wind, visibility,
                     dew, solar, rain, snow, season)

    print("Predicted rentals:", result, "bikes")


# Function 2: Compare weather
def function2():
    hour = int(input("Hour (0-23): "))
    temperature = float(input("Temperature (°C): "))

    print("Sunny:", predict(hour, temperature, 40, 1, 1000,
                            temperature - 5, 3, 0, 0), "bikes")
    print("Cloudy:", predict(hour, temperature, 60, 2, 800,
                             temperature - 4, 1, 0, 0), "bikes")
    print("Rainy:", predict(hour, temperature, 90, 3, 500,
                            temperature - 2, 0, 5, 0), "bikes")


# Function 3: Compare time
def function3():
    temperature = float(input("Temperature (°C): "))

    print("Morning:", predict(8, temperature, 50, 2, 1000,
                              temperature - 5, 1, 0, 0), "bikes")
    print("Afternoon:", predict(14, temperature, 50, 2, 1000,
                                temperature - 5, 3, 0, 0), "bikes")
    print("Evening:", predict(18, temperature, 50, 2, 1000,
                              temperature - 5, 0, 0, 0), "bikes")


# Main menu
while True:
    print("\n===== Seoul Bike Rental Prediction =====")
    print("1. Predict bicycle rentals")
    print("2. Compare rentals by weather")
    print("3. Compare rentals by time")
    print("0. Exit")

    choice = input("Select a function: ")

    if choice == "1":
        function1()
    elif choice == "2":
        function2()
    elif choice == "3":
        function3()
    elif choice == "0":
        print("Thank you for using the service.")
        break
    else:
        print("Please enter a valid number.")
