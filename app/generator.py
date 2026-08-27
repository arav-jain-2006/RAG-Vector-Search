from google.genai import types
from .router import RouterOutput


def generate_answer(context: str, question: str, model: str = "gemini-2.5-flash") -> str:
    """Generate answer using Gemini API."""
    from google.genai import client
    from dotenv import load_dotenv
    import os

    load_dotenv(override=True)
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your-google-api-key-here":
        return f"[Mock Answer] Synthesized answer for query '{question}' based on context."

    client = client.Client(api_key=api_key)

    prompt = f"""Context information is below:
---------------------
{context}
---------------------
Given the context information above, answer the question: {question}

Answer:"""

    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
        )
        return response.text if response else "Unable to generate answer"
    except Exception as e:
        # Fallback to gemini-2.5-flash if requested model raises error
        if model != "gemini-2.5-flash":
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            return response.text if response else "Unable to generate answer"
        raise e