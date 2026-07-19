import json
from pathlib import Path

# ── PATH SETUP ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "poi"


# ── POI CLASS ─────────────────────────────────────────────────────────────────
class Poi:
    """
    Loads POI (Point of Interest) coordinates from JSON files.
    Unlike CSVs, POI data is a name → coordinates lookup dictionary.
    """

    def __init__(self):
        self._cache = {}

    def _load(self, city):
        city = city.lower()

        if city in self._cache:
            return self._cache[city]

        file_path = DATA_DIR / city / "poi.json"

        if not file_path.exists():
            raise FileNotFoundError(
                f"POI data not found for city: '{city}'\n"
                f"Expected at: {file_path}"
            )

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._cache[city] = data

        print(f"[Poi] Loaded {len(data)} POIs for '{city}'")
        return data

    def get_coordinates(self, city, name):
        """
        Given a place name, return (lat, lon).
        Returns None if not found.
        """
        data = self._load(city)

        if name in data:
            entry = data[name]
            return (entry["lat"], entry["lon"])

        return None

    def get_all_names(self, city):
        """Return list of every POI name in the city."""
        data = self._load(city)
        return list(data.keys())

    def exists(self, city, name):
        """Check if a place exists in the POI database."""
        data = self._load(city)
        return name in data