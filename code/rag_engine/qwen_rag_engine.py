# qwen_rag_engine.py

import json
import pandas as pd
import streamlit as st
import ollama
import re
from qdrant_client import QdrantClient, models
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedders.qwen_embedder import embed_texts, embed_one

QDRANT_URL = "https://1052aa91-08b4-4cc7-9e53-cb0847692ac3.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.gUPgQUqxQF8edZ4Tl4q0q_8hS5HkkcVNwVaLnZTjccQ"
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

QWEN_GEN_MODEL = "qwen3:4b"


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


def perform_rag_qwen(query: str, pincode: str) -> str:
    """
    Qwen-based RAG using Ollama:
    - Embed query using Qwen embeddings
    - Search in `offers_qwen` collection
    - Use Qwen LLM to select and recommend products
    - Return JSON with product details and recommendation
    """
    if not query:
        return json.dumps({"error": "Please enter a product-related query."})

    try:
        print(f"🔍 [QWEN RAG] Starting query: '{query}' for pincode: {pincode}")

        # -----------------------------
        # 1) Embed query using Qwen
        # -----------------------------
        qvec = embed_one(query)
        print("✅ [QWEN RAG] Query embedded successfully")

        # -----------------------------
        # 2) Pincode filter
        # -----------------------------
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

        # -----------------------------
        # 3) Vector search for top 5 products
        # -----------------------------
        hits = qdrant.search(
            collection_name="offers_qwen",
            query_vector=qvec,
            query_filter=filter_cond,
            limit=5
        )

        docs = [h.payload for h in hits]
        if not docs:
            print(f"❌ [QWEN RAG] No products found for query")
            return json.dumps({"error": "No matching products found for your query."})

        print(f"📊 [QWEN RAG] Found {len(docs)} products from vector search")
        print(f"🤖 [QWEN RAG] Sending {len(docs)} products to Qwen LLM for selection")

        # Store for debugging
        df = pd.DataFrame(docs)
        print("Debug: Top 5 products retrieved:")
        print(df.head())
        
        # Debug: Check if product_url exists in the data
        print("\nDebug: Product URLs in retrieved data:")
        for i, doc in enumerate(docs):
            url = doc.get('product_url', 'MISSING_KEY')
            print(f"  Product {i+1}: {doc.get('product_name', 'N/A')} | URL: {url}")
        
        # Store in session state for later use
        if hasattr(st, 'session_state'):
            st.session_state["last_top5_df"] = df.copy()

        # -----------------------------
        # 4) Build context for LLM
        # -----------------------------
        context_lines = [
            f"Product {i+1}: {d['product_name']} | Store: {d['store_name']} | Price: €{d['price']:.2f} | Category: {d['category']} | URL: {d.get('product_url', 'N/A')}"
            for i, d in enumerate(docs)
        ]
        context = "\n".join(context_lines)
        
        # Debug: Show what context is being sent to LLM
        print(f"\nDebug: Context being sent to LLM:")
        print(context)

        # -----------------------------
        # 5) LLM prompt (simplified for Qwen)
        # -----------------------------
        simple_prompt = f"""You are a shopping assistant. From these products, pick the 2 best matches for "{query}" and respond in JSON format.

Products:
{context}

Respond with exactly this JSON structure (no other text):
{{
  "products": [
    {{"product_name": "exact product name from list", "price": actual_price_number, "store": "exact store name", "product_url": "actual URL from list or null if N/A"}},
    {{"product_name": "exact product name from list", "price": actual_price_number, "store": "exact store name", "product_url": "actual URL from list or null if N/A"}}
  ],
  "recommendation": "Brief comparison and recommendation."
}}

IMPORTANT: Use the EXACT product names, prices, store names, URLs, and pincodes from the products list above. If URL shows 'N/A', use null."""

        print(f"📝 [QWEN RAG] Prompt length: {len(simple_prompt)} characters")
        print(f"📝 [QWEN RAG] Number of products in context: {len(docs)}")
        
        # -----------------------------
        # 6) Generate response using Qwen
        # -----------------------------
        print(f"🤖 [QWEN RAG] Calling Qwen LLM...")
        print(f"🤖 [QWEN RAG] Using model: {QWEN_GEN_MODEL}")
        
        try:
            # Try without format parameter first (more reliable)
            response = ollama.generate(
                model=QWEN_GEN_MODEL,
                prompt=simple_prompt,
                options={
                    "temperature": 0.1,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1
                }
            )
            
            raw_response = response.get("response", "").strip()
            print(f"🤖 [QWEN RAG] Raw response length: {len(raw_response)}")
            print(f"🤖 [QWEN RAG] Raw response preview: {raw_response[:200]}...")
            
            if not raw_response:
                raise ValueError("Empty response from Qwen")
                
        except Exception as ollama_error:
            print(f"❌ [QWEN RAG] Ollama generation failed: {ollama_error}")
            raise Exception(f"Qwen LLM failed: {ollama_error}")

        # -----------------------------
        # 7) Parse JSON response
        # -----------------------------
        try:
            # Extract JSON from response (Qwen might add extra text)
            cleaned = extract_json(raw_response)
            
            # If no JSON brackets found, try to find JSON in the middle
            if not cleaned.startswith('{'):
                # Look for JSON pattern in the text
                json_pattern = r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}'
                matches = re.findall(json_pattern, raw_response, re.DOTALL)
                if matches:
                    cleaned = matches[0]  # Take first JSON-like match
                    print(f"🔍 [QWEN RAG] Extracted JSON pattern: {cleaned[:100]}...")
                else:
                    print(f"❌ [QWEN RAG] No JSON pattern found in response")
                    raise json.JSONDecodeError("No JSON found", raw_response, 0)
            
            json_response = json.loads(cleaned)
            print("✅ [QWEN RAG] JSON parsed successfully")
            
            # Validate the structure
            if "products" not in json_response or not isinstance(json_response["products"], list):
                print("❌ [QWEN RAG] Invalid JSON structure - missing products")
                raise ValueError("Invalid response structure")
                
            return json.dumps(json_response, indent=2)

        except (json.JSONDecodeError, ValueError) as e:
            print(f"❌ [QWEN RAG] JSON parse failed: {e}")
            print(f"❌ [QWEN RAG] Problematic response: {raw_response}")
            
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
                "recommendation": "Qwen LLM response was invalid. Showing first 2 retrieved products based on similarity."
            }
            return json.dumps(fallback_response, indent=2)

    except Exception as e:
        print(f"❌ [QWEN RAG] Error: {e}")
        return json.dumps({
            "success": False,
            "error": f"Error during Qwen product search: {str(e)}"
        })