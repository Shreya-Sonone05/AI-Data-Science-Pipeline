# Titanic Survival Prediction - AI Data Science Pipeline

An end-to-end machine learning project that predicts whether a Titanic passenger would survive based on passenger and travel information.

The project covers data cleaning, feature engineering, exploratory data analysis, machine learning, model evaluation, hyperparameter tuning, and an interactive Streamlit prediction application.

## Project Features

* Data cleaning and preprocessing
* Feature engineering
* Exploratory data analysis
* Logistic Regression and Random Forest models
* 5-fold cross-validation
* Random Forest hyperparameter tuning using GridSearchCV
* Model evaluation using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC
* Feature importance analysis
* Command-line prediction using `predict.py`
* Interactive Streamlit prediction application
* Gemini-powered data analysis component

## Tech Stack

### Programming and Data Science

* Python
* Pandas
* NumPy
* Scikit-learn

### Machine Learning

* Logistic Regression
* Random Forest
* GridSearchCV
* Cross-Validation
* Model Evaluation

### Visualization

* Matplotlib
* Seaborn

### AI

* Google Gemini API
* `google-genai`

### Web Application

* Streamlit

### Model and Data Management

* Joblib
* CSV

### Development Tools

* Git
* GitHub
* Python Virtual Environment

## Project Structure

```text
AI-Data-Science-Pipeline/
|
+-- agents/
|   +-- data_analyst_agent.py
|
+-- data/
|   +-- The Titanic dataset.csv
|
+-- utils/
|   +-- model.py
|   +-- preprocessing.py
|
+-- app.py
+-- main.py
+-- predict.py
+-- requirements.txt
+-- README.md
+-- .gitignore
```

### File Description

| File / Folder      | Purpose                                                |
| ------------------ | ------------------------------------------------------ |
| `data/`            | Contains the Titanic dataset                           |
| `agents/`          | Contains the AI data analyst component                 |
| `utils/`           | Contains reusable preprocessing and model-related code |
| `main.py`          | Main machine learning pipeline                         |
| `predict.py`       | Command-line prediction interface                      |
| `app.py`           | Streamlit web application                              |
| `requirements.txt` | Python dependencies                                    |
| `.gitignore`       | Files excluded from Git                                |

## Data Processing and Feature Engineering

The dataset is cleaned before model training by handling missing values and preparing the required features.

Feature engineering includes:

* Passenger title extraction
* Family size
* Age group
* Categorical feature encoding
* Numerical feature preprocessing

The final machine learning features are:

```text
pclass
gender
age
fare
embarked
title
family_size
age_group
```

The target variable is:

```text
survived
```

## Machine Learning Results

Two main machine learning approaches were evaluated:

* Logistic Regression
* Random Forest

The Random Forest model was further optimized using `GridSearchCV`.

### Model Comparison

| Model               | Test Accuracy | CV Accuracy | ROC-AUC |
| ------------------- | ------------: | ----------: | ------: |
| Logistic Regression |        79.23% |      80.77% |  83.18% |
| Random Forest       |        80.77% |      79.13% |  82.99% |
| Tuned Random Forest |        80.00% |      81.83% |  82.99% |

### Final Model

The final selected model is:

**Tuned Random Forest**

It was selected because it achieved the highest cross-validation accuracy.

Best parameters:

```text
n_estimators = 200
max_depth = 5
min_samples_split = 2
min_samples_leaf = 1
```

### Final Model Performance

* Test Accuracy: **80.00%**
* Cross-Validation Accuracy: **81.83%**
* ROC-AUC: **82.99%**

## Feature Importance

The tuned Random Forest model identified the following features as important predictors of survival:

| Feature         | Importance |
| --------------- | ---------: |
| Gender - Female |     20.13% |
| Title - Mr      |     18.66% |
| Gender - Male   |     15.91% |
| Passenger Class |     10.25% |
| Fare            |      7.93% |
| Family Size     |      5.64% |
| Title - Mrs     |      5.10% |
| Age             |      4.58% |
| Title - Miss    |      3.77% |
| Embarked - C    |      2.14% |

The results show that gender, passenger class, fare, title, family size, and age are among the important features used by the Random Forest model.

## Interactive Prediction App

The project includes a Streamlit-based web application that allows users to enter passenger information and receive a survival prediction.

### Input Features

The application accepts:

* Passenger Class
* Gender
* Age
* Fare
* Embarked Port
* Passenger Title
* Family Size
* Age Group

 Prediction Output

The application displays:

* Survival Prediction
* Survival Probability

Example:

text
Prediction: SURVIVED
Survival Probability: 91.87%


The application uses the saved preprocessing pipeline and tuned Random Forest model to transform user input and generate the prediction.

 How to Run

 1. Clone the Repository

bash
git clone https://github.com/Shreya-Sonone05/AI-Data-Science-Pipeline.git
cd AI-Data-Science-Pipeline


 2. Create a Virtual Environment

bash
python -m venv venv


 3. Activate the Virtual Environment

For Windows PowerShell:

powershell
venv\Scripts\activate


 4. Install Dependencies

bash
pip install -r requirements.txt

 5. Run the Machine Learning Pipeline

bash
python main.py


 6. Run Command-Line Prediction

bash
python predict.py


 7. Run the Streamlit Application

bash
streamlit run app.py


The Streamlit application will open in the browser and provide an interactive interface for making Titanic survival predictions.

 AI Data Analysis
The project also includes a Gemini-powered data analysis component.

The AI component is designed to analyze the dataset and provide additional data-related insights.

The Gemini API key should be stored locally in a `.env` file and should never be committed to GitHub.

Future Improvements

* Deploy the Streamlit application online
* Add more machine learning models for comparison
* Improve feature validation and handling of inconsistent passenger information
* Add interactive data visualizations to the Streamlit application
* Improve the user interface and overall application design
* Add automated testing for the prediction pipeline
* Improve the AI-powered data analysis component
 Conclusion

This project demonstrates an end-to-end machine learning workflow, from raw dataset processing and feature engineering to model selection, evaluation, and deployment through an interactive web application.

It combines traditional machine learning techniques with an AI-powered data analysis component to create a complete data science project.
n.