import pandas as pd


def load_data(file_path):
    """Load the Titanic dataset."""
    df = pd.read_csv(file_path, header=1)
    return df


def clean_data(df):
    """Clean the Titanic dataset."""

    # Rename the passenger name column
    df = df.rename(columns={"Unnamed: 3": "name"})

    # Convert invalid values to missing values
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["fare"] = pd.to_numeric(df["fare"], errors="coerce")

    # Remove exact duplicate rows
    df = df.drop_duplicates()

    # Fill missing numerical values
    df["age"] = df["age"].fillna(df["age"].median())
    df["fare"] = df["fare"].fillna(df["fare"].median())
    df["family"] = df["family"].fillna(df["family"].median())

    # Fill missing categorical values
    df["gender"] = df["gender"].fillna(df["gender"].mode()[0])
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    return df