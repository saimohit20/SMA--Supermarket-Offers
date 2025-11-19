import streamlit as st
import pandas as pd
import json
import google.generativeai as genai
from qdrant_client import QdrantClient
from qdrant_client.http import models

QDRANT_URL = "https://1052aa91-08b4-4cc7-9e53-cb0847692ac3.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.gUPgQUqxQF8edZ4Tl4q0q_8hS5HkkcVNwVaLnZTjccQ"
GENAI_API_KEY = "AIzaSyCNwfalBwGrhf_zSnlZU2IOl7-Mj1fDO9o"

genai.configure(api_key=GENAI_API_KEY)
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

EMBED_MODEL = "text-embedding-004"
GEN_MODEL = "gemini-2.5-flash"

def extract_json(text: str) -> str:
    """
    Removes Markdown code fences (``` or ```json) and returns raw JSON string.
    """
    text = text.strip()

    # If response begins with a code fence
    if text.startswith("```"):
        # Remove the first ```
        parts = text.split("```", 1)
        text = parts[1] if len(parts) > 1 else text
        
        # Remove the closing ```
        if "```" in text:
            text = text.rsplit("```", 1)[0]

    return text.strip()


def perform_rag(query: str, pincode: str) -> str:
    """
    Retrieve products matching query and return JSON with cheapest relevant product.
    Returns JSON string with product details and recommendation.
    """
    if not query:
        return json.dumps({"error": "Please enter a product-related query."})

    try:
        print(f"🔍 [RAG] Starting query: '{query}' for pincode: {pincode}")
        
        # Embed the query
        qvec = genai.embed_content(model=EMBED_MODEL, content=query)["embedding"]
        print(f"✅ [RAG] Query embedded successfully")

        # Filter by pincode
        filter_cond = None
        if pincode != "ALL":
            filter_cond = models.Filter(
                must=[
                    models.FieldCondition(
                        key="pincode",
                        match=models.MatchAny(any=["ALL", pincode])
                    )
                ]
            )

        # Search for top 5 products
        hits = qdrant.search(
            collection_name="offers",
            query_vector=qvec,
            query_filter=filter_cond,
            limit=5
        )

        docs = [h.payload for h in hits]
        if not docs:
            print(f"❌ [RAG] No products found for query")
            return json.dumps({"error": "No matching products found for your query."})

        print(f"📊 [RAG] Found {len(docs)} products from vector search")
        print(f"🤖 [RAG] Sending {len(docs)} products to LLM for selection")

        # Store for debugging
        if "last_top5_df" in st.session_state:
            df = pd.DataFrame(docs)
            print("Debug:Top 5 products retrieved:",df.head())
            st.session_state["last_top10_df"] = df.copy()

        # Build context for LLM
        context_lines = [
            f"Product {i+1}: {d['product_name']} | Store: {d['store_name']} | Price: €{d['price']:.2f} | Category: {d['category']} | URL: {d.get('product_url', 'N/A')}"
            for i, d in enumerate(docs)
        ]
        context = "\n".join(context_lines)

        # LLM prompt
        prompt = f"""
You are a supermarket shopping assistant. Based on the user query, select the products that BEST MATCH the query from the available options.

User query: "{query}"

Available products:
{context}

Your task:
1. Identify which products actually match the user's query (ignore irrelevant products)
2. Select EXACTLY 2 products that match the query best
3. If multiple products match equally well, prioritize the CHEAPER ones
4. Provide a comparison and recommendation explaining which products are better and why

Return your response in this EXACT JSON format:
{{
  "products": [
    {{
      "product_name": "exact product name",
      "price": price_as_number,
      "store": "store name", 
      "product_url": "product URL or null",
      "pincode": "product pincode"
    }},
    {{
      "product_name": "exact product name",
      "price": price_as_number,
      "store": "store name", 
      "product_url": "product URL or null",
      "pincode": "product pincode"
    }}
  ],
  "recommendation": "Compare the products and clearly state which ones are the better options and why. Don't provide more than 2-3 sentences."
}}

IMPORTANT: Return ONLY valid JSON, no additional text. Always provide exactly 2 products that match the user's query.
"""

        model = genai.GenerativeModel(GEN_MODEL)
        resp = model.generate_content(prompt,generation_config=genai.types.GenerationConfig(
        response_mime_type="application/json")
)

        # Debug
        print(f"LLM: Prompt sent:\n{prompt}")
        print(f"LLM: Raw response: {resp.text}")

        # JSON parsing with cleanup
        try:
            cleaned = extract_json(resp.text)
            json_response = json.loads(cleaned)
            print(" JSON parsed successfully")
            return json.dumps(json_response, indent=2)

        except json.JSONDecodeError as e:
            print(f"❌ [RAG] JSON parse failed:")
            # Fallback response
            fallback_response = {
                "products": [
                    {
                        "product_name": doc['product_name'],
                        "price": float(doc['price']),
                        "store": doc['store_name'],
                        "product_url": doc.get('product_url'),
                        "pincode": doc['pincode']
                    } for doc in docs[:2]
                ],
                "recommendation": "LLM response was invalid. Showing first 2 retrieved products."
            }
            return json.dumps(fallback_response, indent=2)

    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Error during product search: {str(e)}"
        })