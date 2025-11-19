# helpers.py

def clean_price(value):
    """Convert price string to float. If conversion fails, returns None."""
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(value.replace("€", "").replace(",", ".").strip())
    except:
        return None


def build_unique_key(row):
    """Dedupe key: same product_name + store_name + price."""
    return f"{row['product_name']}_{row['store_name']}_{row['price']}"
