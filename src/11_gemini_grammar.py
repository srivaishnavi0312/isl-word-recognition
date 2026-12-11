
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

# Project root directory
ROOT = Path(__file__).resolve().parent.parent

# Load local environment variables
load_dotenv(ROOT / ".env")

# Support both local .env and Streamlit Cloud Secrets
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    try:
        import streamlit as st
        API_KEY = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        API_KEY = None

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

def correct_grammar(input_text):
    """
    Correct English grammar using Google Gemini.
    Preserves the original meaning.
    """

    if not input_text or not input_text.strip():
        return ""

    if not API_KEY or API_KEY.strip() == "YOUR_ACTUAL_API_KEY":
        raise ValueError(
            "Gemini API key is missing. Check your .env file."
        )

    client = genai.Client(api_key=API_KEY.strip())

    prompt = f"""
Correct the English grammar of the following text.

Instructions:
1. Preserve the original meaning.
2. Do not add new information.
3. Use simple, natural English.
4. Return only the corrected sentence.
5. Do not provide explanations.

Text: {input_text}
"""

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt
        )

        corrected_text = (response.text or "").strip()

        if not corrected_text:
            raise RuntimeError(
                "Gemini returned an empty response."
            )

        return corrected_text

    except Exception as error:
        raise RuntimeError(
            f"Gemini grammar correction failed: {error}"
        ) from error

if __name__ == "__main__":

    print("=" * 45)
    print("GEMINI ISL GRAMMAR CORRECTION TEST")
    print("=" * 45)

    sample_text = input(
        "\nEnter recognized English text: "
    )

    try:
        result = correct_grammar(sample_text)

        print("\nOriginal text:")
        print(sample_text)

        print("\nCorrected text:")
        print(result)

        print("\nGemini grammar correction successful!")

    except Exception as error:
        print("\nGemini error:")
        print(error)