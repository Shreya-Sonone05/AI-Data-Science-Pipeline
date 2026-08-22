import streamlit as st
import joblib
import pandas as pd

# ==============================
# LOAD MODEL
# ==============================

model = joblib.load("tuned_random_forest.pkl")
preprocessor = joblib.load("preprocessor.pkl")

# ==============================
# PAGE CONFIGURATION
# ==============================

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# ==============================
# TITLE
# ==============================

st.title("🚢 Titanic Survival Predictor")
st.write(
    "Enter passenger details to predict the probability of survival."
)

st.divider()

# ==============================
# USER INPUT
# ==============================

pclass = st.selectbox(
    "Passenger Class",
    [1, 2, 3]
)

gender = st.selectbox(
    "Gender",
    ["female", "male"]
)

age = st.number_input(
    "Age",
    min_value=0,
    max_value=100,
    value=25,
    step=1
)

fare = st.number_input(
    "Fare",
    min_value=0.0,
    value=80.0
)

embarked = st.selectbox(
    "Embarked",
    ["C", "Q", "S"]
)

# ==============================
# TITLE OPTIONS BASED ON GENDER
# ==============================

if gender == "female":

    title_options = [
        "Miss",
        "Mrs",
        "Ms",
        "Mme",
        "Lady",
        "Dona",
        "the Countess"
    ]

else:

    title_options = [
        "Mr",
        "Master",
        "Dr",
        "Rev",
        "Col",
        "Major",
        "Capt",
        "Sir",
        "Jonkheer",
        "Don"
    ]

title = st.selectbox(
    "Title",
    title_options
)

family_size = st.number_input(
    "Family Size",
    min_value=1,
    max_value=20,
    value=2
)

# ==============================
# AUTOMATIC AGE GROUP
# ==============================

if age < 13:
    age_group = "Child"

elif age < 18:
    age_group = "Teenager"

elif age < 30:
    age_group = "Young Adult"

elif age < 60:
    age_group = "Adult"

else:
    age_group = "Senior"

st.info(f"Age Group automatically determined: **{age_group}**")

# ==============================
# PREDICTION
# ==============================

if st.button("🔮 Predict Survival"):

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

    passenger_processed = preprocessor.transform(
        passenger
    )

    prediction = model.predict(
        passenger_processed
    )[0]

    probability = model.predict_proba(
        passenger_processed
    )[0][1]

    st.divider()

    # ==============================
    # DISPLAY RESULT
    # ==============================

    if prediction == 1:

        st.success("🎉 Prediction: SURVIVED")

    else:

        st.error("❌ Prediction: DID NOT SURVIVE")

    st.metric(
        "Survival Probability",
        f"{probability * 100:.2f}%"
    )