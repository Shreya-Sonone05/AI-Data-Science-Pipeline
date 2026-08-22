import joblib
import pandas as pd

# ==============================
# LOAD SAVED MODEL
# ==============================

model = joblib.load("tuned_random_forest.pkl")
preprocessor = joblib.load("preprocessor.pkl")

print("\n========== TITANIC SURVIVAL PREDICTOR ==========\n")

# ==============================
# USER INPUT
# ==============================

pclass = int(input("Passenger Class (1/2/3): "))
gender = input("Gender (male/female): ").lower()
age = float(input("Age: "))
fare = float(input("Fare: "))
embarked = input("Embarked (C/Q/S): ").upper()
title = input("Title (Mr/Miss/Mrs/Master/etc.): ")
family_size = int(input("Family Size: "))
age_group = input(
    "Age Group (Child/Teenager/Young Adult/Adult/Senior): "
)

# ==============================
# CREATE INPUT DATAFRAME
# ==============================

passenger = pd.DataFrame([{
    "pclass": pclass,
    "gender": gender,
    "age": age,
    "fare": fare,
    "embarked": embarked,
    "title": title,
    "family_size": family_size,
    "age_group": age_group
}])

# ==============================
# PREPROCESS INPUT
# ==============================

passenger_processed = preprocessor.transform(passenger)

# ==============================
# PREDICTION
# ==============================

prediction = model.predict(passenger_processed)[0]

probability = model.predict_proba(
    passenger_processed
)[0][1]

# ==============================
# DISPLAY RESULT
# ==============================

print("\n========== RESULT ==========")

if prediction == 1:
    print("Prediction: SURVIVED")
else:
    print("Prediction: DID NOT SURVIVE")

print(f"Survival Probability: {probability * 100:.2f}%")