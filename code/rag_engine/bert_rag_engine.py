# bert_rag_engine.py
import json
import pandas as pd
from qdrant_client import QdrantClient, models
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from embedders.bert_embedder import bert_embed
QDRANT_URL = "https://1052aa91-08b4-4cc7-9e53-cb0847692ac3.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.gUPgQUqxQF8edZ4Tl4q0q_8hS5HkkcVNwVaLnZTjccQ"


qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def perform_rag_bert(query: str, pincode: str) -> str:
    """
    BERT baseline RAG:
    - Embed query with BERT
    - Search offers_bert
    - Return 2 cheapest products (from top hits) in JSON format.
    No LLM involved.
    """
    if not query:
        return json.dumps({"error": "Please enter a product-related query."})

    try:
        print(f"🔍 [BERT RAG] Starting query: '{query}' for pincode: {pincode}")

        # Embed query with BERT
        qvec = bert_embed(query)[0]
        print("✅ [BERT RAG] Query embedded successfully")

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

        # Search in offers_bert
        hits = qdrant.search(
            collection_name="offers_bert",
            query_vector=qvec,
            query_filter=filter_cond,
            limit=5
        )

        docs = [h.payload for h in hits]
        if not docs:
            print("❌ [BERT RAG] No products found for query")
            return json.dumps({"error": "No matching products found for your query."})

        print(f"📊 [BERT RAG] Found {len(docs)} products from vector search")

        # Optional: store for debugging like original code
        try:
            import streamlit as st
            df = pd.DataFrame(docs)
            st.session_state["last_top10_df_bert"] = df.copy()
        except Exception:
            pass

        # Pick top 2 by similarity (first 2 from vector search results)
        top2 = docs[:2]

        products_json = []
        for d in top2:
            products_json.append({
                "product_name": d["product_name"],
                "price": float(d["price"]),
                "store": d["store_name"],
                "product_url": d.get("product_url"),
                "pincode": d["pincode"]
            })

        recommendation = (
            "Based on BERT vector search, here are the two most relevant "
            "products matching your query by semantic similarity."
        )

        response = {
            "products": products_json,
            "recommendation": recommendation
        }
        return json.dumps(response, indent=2)

    except Exception as e:
        return json.dumps({
            "success": False,
            "error": f"Error during BERT product search: {str(e)}"
        })