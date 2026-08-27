import os
import re
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from google.genai import client, types


class RouterOutput(BaseModel):
    mode: str = Field(..., description="vector|graph|hybrid")
    entities: List[str] = Field(default_factory=list, description="extracted named entities")
    top_k: int = Field(5, ge=1, le=20, description="vector results limit")
    max_hops: int = Field(2, ge=1, le=5, description="graph traversal hops")


def route_query(query: str, model: str = "gemini-2.5-flash") -> RouterOutput:
    """Dynamically route query using Gemini Structured Outputs.
    
    Determines retrieval mode ('vector' | 'graph' | 'hybrid'), extracts entities,
    and calculates optimal top_k and max_hops.
    """
    load_dotenv(override=True)
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key or api_key == "your-google-api-key-here":
        # Rule-based fallback if API key is not set
        entities = re.findall(r'[A-Z][a-z]+(?:[\s-][A-Z][a-z]+)*', query)
        return RouterOutput(
            mode="hybrid",
            entities=entities if entities else ["Plan"],
            top_k=5,
            max_hops=2,
        )

    cli = client.Client(api_key=api_key)

    prompt = f"""You are an expert Query Router for a Hybrid RAG System (Vector Search + Knowledge Graph).
Analyze the query and determine:
1. 'mode': 
   - 'vector' if query asks for general text similarity, summaries, or open descriptions.
   - 'graph' if query focuses on entity relationships, attributes, connections, or hops.
   - 'hybrid' if query asks for both entity attributes and broader contextual information.
2. 'entities': Extract explicit named entities or key concepts mentioned in the query.
3. 'top_k': Optimal number of vector results (1-10).
4. 'max_hops': Graph traversal depth (1-3).

QUERY: {query}"""

    try:
        response = cli.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=RouterOutput,
            ),
        )
        if response.text:
            output = RouterOutput.model_validate_json(response.text)
            # Ensure mode is normalized to one of the 3 valid values
            if output.mode.lower() not in ["vector", "graph", "hybrid"]:
                output.mode = "hybrid"
            return output
    except Exception:
        pass

    # Heuristic fallback if LLM routing fails
    entities = re.findall(r'[A-Z][a-z]+(?:[\s-][A-Z][a-z]+)*', query)
    return RouterOutput(
        mode="hybrid",
        entities=entities if entities else [],
        top_k=5,
        max_hops=2,
    )