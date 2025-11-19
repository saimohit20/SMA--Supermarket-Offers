"""
Pincode Manager - Centralized pincode registry management for supermarket offers system.

This module handles the tracking of scraped data by pincode to prevent duplicate scraping
and maintain data consistency across different AI models (Gemini, BERT, Qwen).
"""

from qdrant_client import QdrantClient, models
from datetime import datetime
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Qdrant connection details
QDRANT_URL = "https://1052aa91-08b4-4cc7-9e53-cb0847692ac3.europe-west3-0.gcp.cloud.qdrant.io:6333"
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.gUPgQUqxQF8edZ4Tl4q0q_8hS5HkkcVNwVaLnZTjccQ"

# Initialize Qdrant client
qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)


def update_pincode_registry(pincode: str, num_products: int = None):
    """
    Update the pincode registry in Qdrant to mark that data has been scraped for this pincode.
    
    Args:
        pincode (str): The pincode that was scraped
        num_products (int, optional): Number of products scraped for logging purposes
    
    Returns:
        bool: True if successful, False otherwise
    """
    try:
        logger.info(f"📝 [PincodeManager] Updating registry for pincode: {pincode}")
        
        # Check if pincodes collection exists, create if not
        try:
            collections = qdrant.get_collections()
            pincode_collection_exists = any(
                collection.name == "pincodes" 
                for collection in collections.collections
            )
            
            if not pincode_collection_exists:
                logger.info("📂 [PincodeManager] Creating pincodes collection...")
                qdrant.create_collection(
                    collection_name="pincodes",
                    vectors_config=models.VectorParams(size=1, distance=models.Distance.COSINE)
                )
                logger.info("✅ [PincodeManager] Pincodes collection created")
                
        except Exception as e:
            logger.warning(f"⚠️ [PincodeManager] Could not check/create collection: {e}")
        
        # Add/update the pincode entry
        timestamp = datetime.now().isoformat()
        
        payload = {
            "pincode": pincode,
            "scraped_at": timestamp,
            "status": "completed"
        }
        
        if num_products is not None:
            payload["num_products"] = num_products
            
        # Use a dummy vector since we only need the payload for tracking
        qdrant.upsert(
            collection_name="pincodes",
            points=[
                models.PointStruct(
                    id=hash(pincode) % (2**63 - 1),  # Generate consistent ID from pincode
                    vector=[0.0],  # Dummy vector
                    payload=payload
                )
            ]
        )
        
        logger.info(f"✅ [PincodeManager] Successfully updated registry for pincode: {pincode}")
        
        if num_products is not None:
            logger.info(f"📊 [PincodeManager] Tracked {num_products} products for pincode {pincode}")
            
        return True
        
    except Exception as e:
        logger.error(f"❌ [PincodeManager] Failed to update registry for pincode {pincode}: {e}")
        return False


def check_pincode_exists(pincode: str):
    """
    Check if a pincode already exists in the registry.
    
    Args:
        pincode (str): The pincode to check
        
    Returns:
        bool: True if pincode exists, False otherwise
    """
    try:
        logger.info(f"🔍 [PincodeManager] Checking if pincode exists: {pincode}")
        
        found, _ = qdrant.scroll(
            collection_name="pincodes",
            scroll_filter=models.Filter(
                must=[models.FieldCondition(key="pincode", match=models.MatchValue(value=pincode))]
            ),
            limit=1
        )
        
        if found:
            logger.info(f"✅ [PincodeManager] Found existing data for pincode: {pincode}")
            return True
        else:
            logger.info(f"❌ [PincodeManager] No data found for pincode: {pincode}")
            return False
            
    except Exception as e:
        logger.error(f"❌ [PincodeManager] Error checking pincode {pincode}: {e}")
        return False
