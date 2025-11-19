# qwen_scraper_engine.py

import pandas as pd
import ollama
from qdrant_client import QdrantClient, models
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cleaning.helpers import clean_price, build_unique_key
QDRANT_URL = "https://1052aa91-08b4-4cc7-9e53-cb0847692ac3.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.gUPgQUqxQF8edZ4Tl4q0q_8hS5HkkcVNwVaLnZTjccQ"
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
QWEN_EMBED_MODEL = "qwen3-embedding:4b"


# ----------------------------------------------------
# Qwen embedding helper
# ----------------------------------------------------

def qwen_embed(texts):
    vectors = []
    for t in texts:
        resp = ollama.embeddings(model=QWEN_EMBED_MODEL, prompt=t)

        if "embedding" in resp:
            vectors.append(resp["embedding"])
        elif "embeddings" in resp:
            vectors.append(resp["embeddings"][0])
        else:
            raise RuntimeError(f"❌ Unexpected embedding response: {resp}")

    return vectors



# ----------------------------------------------------
# INGESTION INTO offers_qwen
# ----------------------------------------------------

def ingest_qwen(df: pd.DataFrame, pincode: str):
    """
    Ingests scraped DataFrame into Qdrant (offers_qwen) using Qwen embeddings.
    df is provided externally (scraped once).
    """
    try:
        print(f"🧹 [Qwen] Cleaning data...")

        df["price"] = df["price"].apply(clean_price)
        df = df.dropna(subset=["product_name", "price"])
        df = df[df["product_name"].str.strip() != ""]

        df["unique_key"] = df.apply(build_unique_key, axis=1)
        print(f"🧹 Cleaned items: {len(df)}")

        # ----------------------------------------------------
        # FETCH EXISTING QWEN ITEMS
        # ----------------------------------------------------

        print("📝 [Qwen] Loading existing items from offers_qwen...")
        existing = []
        offset = None

        while True:
            items, offset = qdrant.scroll(
                collection_name="offers_qwen",
                limit=200,
                with_vectors=False,
                offset=offset
            )
            if not items:
                break

            existing.extend(items)

            if offset is None:
                break

        existing_map = {
            f"{pt.payload['product_name']}_{pt.payload['store_name']}_{pt.payload['price']}":
                {"id": pt.id, "pincode": pt.payload["pincode"]}
            for pt in existing
        }

        print(f"📝 {len(existing_map)} existing Qwen items found")

        # ----------------------------------------------------
        # SPLIT INTO NEW + UPDATE
        # ----------------------------------------------------

        new_rows = []
        update_ids = []

        for _, row in df.iterrows():
            key = row["unique_key"]
            if key in existing_map:
                if existing_map[key]["pincode"] != "ALL":
                    update_ids.append(existing_map[key]["id"])
            else:
                new_rows.append(row)

        print(f"🆕 New Qwen items: {len(new_rows)}")
        print(f"🔄 Update to ALL: {len(update_ids)}")

        # ----------------------------------------------------
        # UPDATE EXISTING TO ALL
        # ----------------------------------------------------

        if update_ids:
            qdrant.set_payload(
                collection_name="offers_qwen",
                payload={"pincode": "ALL"},
                points=update_ids
            )
            print("✅ Updated old Qwen items to ALL")

        # ----------------------------------------------------
        # INGEST NEW ITEMS
        # ----------------------------------------------------

        if new_rows:
            new_df = pd.DataFrame(new_rows)

            # build pagecontent like other models
            new_df["pagecontent"] = new_df.apply(
                lambda r: (
                    f"{r['product_name']} at {r['store_name']} for {r['price']} EUR | "
                    f"category: {r['category']} | pincode: {pincode}"
                ),
                axis=1,
            )

            # EMBEDDINGS — Qwen
            texts = new_df["pagecontent"].tolist()
            print(f"⚡ Embedding {len(texts)} Qwen vectors...")
            embeddings = qwen_embed(texts)
            new_df["embedding"] = embeddings

            # prepare Qdrant points
            points = [
                models.PointStruct(
                    id=abs(hash(row["unique_key"] + "_qwen")) % (10**12),
                    vector=row["embedding"],
                    payload={
                        "category": row["category"],
                        "product_name": row["product_name"],
                        "price": float(row["price"]),
                        "pincode": pincode,
                        "store_name": row["store_name"],
                        "product_url": row.get("product_url"),
                        "etl_version": 1,
                    }
                )
                for _, row in new_df.iterrows()
            ]

            qdrant.upsert("offers_qwen", points)
            print(f"✅ Upserted {len(points)} Qwen items")

        # Note: pincodes collection is updated by Gemini scraper
        print("🎉 Qwen ingestion DONE")

    except Exception as e:
        raise Exception(f"❌ Qwen ingestion failed: {e}")