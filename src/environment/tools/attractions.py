import math
import pandas as pd
from pathlib import Path

# ── PATH SETUP ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "attractions"


# ── ATTRACTIONS CLASS ─────────────────────────────────────────────────────────
class Attractions:
    """
    Loads and searches attraction data (museums, parks, temples, etc).
    Same design pattern as Restaurants.
    """

    def __init__(self):
        self._cache = {}

    def _load(self, city):
        city = city.lower()

        if city in self._cache:
            return self._cache[city]

        file_path = DATA_DIR / city / f"attractions_{city}.csv"

        if not file_path.exists():
            raise FileNotFoundError(
                f"Attraction data not found for city: '{city}'\n"
                f"Expected at: {file_path}"
            )

        df = pd.read_csv(file_path)
        self._cache[city] = df

        print(f"[Attractions] Loaded {len(df)} rows for '{city}'")
        return df

    def keys(self, city):
        df = self._load(city)
        return list(zip(df.columns, df.dtypes))

    def select(self, city, key, func):
        df = self._load(city)
        mask = df[key].apply(func)
        return df[mask]

    def is_open(self, city, attraction_id, time):
        df = self._load(city)
        row = df[df["id"] == attraction_id]

        if row.empty:
            return False

        attraction = row.iloc[0]
        open_time  = str(attraction["opentime"])
        close_time = str(attraction["endtime"])

        return open_time <= time <= close_time

    def nearby(self, city, point, topk=5, max_dist=None):
        df = self._load(city).copy()
        lat1, lon1 = point

        def haversine(row):
            R = 6371
            phi1 = math.radians(lat1)
            phi2 = math.radians(row["lat"])
            d_phi = math.radians(row["lat"] - lat1)
            d_lam = math.radians(row["lon"] - lon1)
            a = (math.sin(d_phi / 2) ** 2
                 + math.cos(phi1) * math.cos(phi2)
                 * math.sin(d_lam / 2) ** 2)
            return R * 2 * math.asin(math.sqrt(a))

        df["_dist_km"] = df.apply(haversine, axis=1)

        if max_dist is not None:
            df = df[df["_dist_km"] <= max_dist]

        return df.nsmallest(topk, "_dist_km").drop(columns=["_dist_km"])

    def types(self, city):
        df = self._load(city)
        return df["type"].dropna().unique().tolist()