"""Generate the synthetic e-commerce sample dataset used by the app.

All data is randomly generated (no real customers). Run from the project root:

    python data/generate_sample_data.py

It writes four CSV files into data/sample/: customers, products, orders, order_items.
The seed is fixed, so every run produces the same files.
"""
from __future__ import annotations

import random
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
OUT_DIR = Path(__file__).resolve().parent / "sample"

N_CUSTOMERS = 1_200
N_ORDERS = 6_000
START = date(2024, 1, 1)
END = date(2025, 12, 31)

REGIONS = {
    "West": [("Los Angeles", "CA"), ("San Diego", "CA"), ("Seattle", "WA"), ("Phoenix", "AZ"), ("Denver", "CO")],
    "Central": [("Chicago", "IL"), ("Dallas", "TX"), ("Houston", "TX"), ("Minneapolis", "MN"), ("Kansas City", "MO")],
    "East": [("New York", "NY"), ("Boston", "MA"), ("Philadelphia", "PA"), ("Baltimore", "MD"), ("Newark", "NJ")],
    "South": [("Atlanta", "GA"), ("Miami", "FL"), ("Charlotte", "NC"), ("Nashville", "TN"), ("Orlando", "FL")],
}

# category -> list of (sub_category, product names, price range)
CATALOG = {
    "Electronics": [
        ("Headphones", ["Wireless Earbuds", "Noise-Cancel Headphones", "Sport Earbuds"], (39, 249)),
        ("Accessories", ["USB-C Charger", "Phone Case", "Laptop Sleeve", "Power Bank"], (12, 69)),
        ("Wearables", ["Fitness Tracker", "Smart Watch"], (79, 329)),
    ],
    "Home & Kitchen": [
        ("Cookware", ["Nonstick Pan Set", "Cast Iron Skillet", "Stock Pot"], (29, 189)),
        ("Appliances", ["Air Fryer", "Coffee Maker", "Blender"], (49, 229)),
        ("Decor", ["Throw Pillow", "Table Lamp", "Wall Clock"], (15, 89)),
    ],
    "Apparel": [
        ("Men", ["Men's Hoodie", "Men's Running Shoes", "Men's Jacket"], (25, 149)),
        ("Women", ["Women's Leggings", "Women's Sneakers", "Women's Rain Jacket"], (22, 159)),
    ],
    "Sports & Outdoors": [
        ("Fitness", ["Yoga Mat", "Adjustable Dumbbells", "Resistance Bands"], (15, 299)),
        ("Camping", ["2-Person Tent", "Sleeping Bag", "Camping Stove"], (35, 199)),
    ],
    "Beauty": [
        ("Skincare", ["Vitamin C Serum", "Daily Moisturizer", "Sunscreen SPF 50"], (12, 59)),
        ("Hair Care", ["Hair Dryer", "Argan Oil Shampoo"], (14, 129)),
    ],
}
CHANNELS = [("Website", 0.55), ("Mobile App", 0.30), ("Marketplace", 0.15)]
PAYMENTS = [("Credit Card", 0.6), ("PayPal", 0.2), ("Debit Card", 0.12), ("Gift Card", 0.08)]
FIRST = ["James", "Mary", "Robert", "Linda", "Michael", "Priya", "David", "Sofia", "Daniel", "Aisha",
         "Kevin", "Emily", "Carlos", "Mei", "Jason", "Olivia", "Arjun", "Grace", "Luis", "Hannah"]
LAST = ["Smith", "Johnson", "Garcia", "Lee", "Patel", "Brown", "Nguyen", "Davis", "Martinez", "Kim",
        "Wilson", "Lopez", "Clark", "Reddy", "Walker", "Young", "Hall", "Allen", "King", "Wright"]


def weighted(rng: random.Random, options):
    names, weights = zip(*options)
    return rng.choices(names, weights=weights, k=1)[0]


def random_day(rng: random.Random) -> date:
    """Pick an order date with growth over time and a Nov/Dec holiday peak."""
    span = (END - START).days
    while True:
        d = START + timedelta(days=rng.randint(0, span))
        weight = 1.0 + 0.35 * ((d - START).days / span)  # business grows ~35% over 2 years
        if d.month in (11, 12):
            weight *= 1.8
        elif d.month in (1, 2):
            weight *= 0.8
        if rng.random() < weight / 2.5:
            return d


def build() -> dict[str, pd.DataFrame]:
    rng = random.Random(SEED)

    customers = []
    for cid in range(1, N_CUSTOMERS + 1):
        region = rng.choice(list(REGIONS))
        city, state = rng.choice(REGIONS[region])
        customers.append({
            "customer_id": cid,
            "customer_name": f"{rng.choice(FIRST)} {rng.choice(LAST)}",
            "segment": weighted(rng, [("Consumer", 0.65), ("Small Business", 0.22), ("Corporate", 0.13)]),
            "city": city,
            "state": state,
            "region": region,
            "signup_date": START - timedelta(days=rng.randint(0, 900)),
        })

    products = []
    pid = 1
    for category, subs in CATALOG.items():
        for sub, names, (lo, hi) in subs:
            for name in names:
                price = round(rng.uniform(lo, hi), 2)
                margin = rng.uniform(0.25, 0.55)
                products.append({
                    "product_id": pid,
                    "product_name": name,
                    "category": category,
                    "sub_category": sub,
                    "unit_price": price,
                    "unit_cost": round(price * (1 - margin), 2),
                })
                pid += 1
    price_by_id = {p["product_id"]: p["unit_price"] for p in products}
    # some products sell far more often than others
    popularity = [rng.paretovariate(1.6) for _ in products]

    orders, items = [], []
    item_id = 1
    for oid in range(1, N_ORDERS + 1):
        cust = rng.choice(customers)
        order_date = random_day(rng)
        channel = weighted(rng, CHANNELS)
        status = weighted(rng, [("Delivered", 0.86), ("Shipped", 0.04), ("Returned", 0.07), ("Cancelled", 0.03)])
        ship_days = rng.randint(1, 3) if cust["region"] == "West" else rng.randint(2, 7)
        orders.append({
            "order_id": oid,
            "customer_id": cust["customer_id"],
            "order_date": order_date,
            "ship_date": None if status == "Cancelled" else order_date + timedelta(days=ship_days),
            "status": status,
            "channel": channel,
            "payment_method": weighted(rng, PAYMENTS),
        })
        for prod in rng.choices(products, weights=popularity, k=rng.choice([1, 1, 1, 2, 2, 3, 4])):
            discount = 0.0
            if order_date.month == 11 and order_date.day >= 20:
                discount = rng.choice([0.15, 0.2, 0.25])  # Black Friday promo
            elif rng.random() < 0.18:
                discount = rng.choice([0.05, 0.1, 0.15])
            items.append({
                "order_item_id": item_id,
                "order_id": oid,
                "product_id": prod["product_id"],
                "quantity": rng.choices([1, 2, 3, 4], weights=[70, 20, 7, 3])[0],
                "unit_price": price_by_id[prod["product_id"]],
                "discount": discount,
            })
            item_id += 1

    return {
        "customers": pd.DataFrame(customers),
        "products": pd.DataFrame(products),
        "orders": pd.DataFrame(orders).sort_values("order_date").reset_index(drop=True),
        "order_items": pd.DataFrame(items),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in build().items():
        path = OUT_DIR / f"{name}.csv"
        df.to_csv(path, index=False)
        print(f"wrote {path.relative_to(OUT_DIR.parent.parent)}  ({len(df):,} rows)")


if __name__ == "__main__":
    main()
