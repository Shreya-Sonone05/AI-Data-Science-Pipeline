import os
from google import genai
from dotenv import load_dotenv


load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def analyze_dataset(profile):

    prompt = f"""
You are a senior data analyst.

Analyze the following dataset profile.

Dataset profile:
{profile}

Identify:

1. Data quality problems
2. Missing-value problems
3. Incorrect or suspicious data types
4. Invalid values
5. Duplicate records
6. Columns that may be identifiers
7. Columns that may be useful for machine learning

For every problem, provide:
- column
- problem
- recommended action
- reason

Do NOT modify the dataset.
Do NOT write Python code.

Return a clear and structured analysis.
"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt
    )

    return response.text