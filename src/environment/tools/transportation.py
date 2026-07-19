import json
import math
from pathlib import Path

# ── PATH SETUP ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "transportation"


# ── TRANSPORTATION CLASS ──────────────────────────────────────────────────────
class Transportation:
    """
    Handles inner-city movement between POIs.
    Covers three modes: walking, metro, taxi.

    Subway data structure:
        List of metro stations, each with:
        - name: station name
        - position: "longitude,latitude" string
    """

    def __init__(self):
        self._subway_cache = {}

    def _load_subways(self):
        """
        Load metro station data.
        Returns a list of station dicts with name and position.
        """
        if "subways" in self._subway_cache:
            return self._subway_cache["subways"]

        file_path = DATA_DIR / "subways.json"

        if not file_path.exists():
            print(f"[Transportation] Subway file not found at: {file_path}")
            return []

        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._subway_cache["subways"] = data
        print(f"[Transportation] Loaded {len(data)} metro stations")
        return data

    def _parse_position(self, position_str):
        """
        Parse position string "longitude,latitude" into (lat, lon) tuple.
        Note: subway data stores as lon,lat — we flip it to lat,lon.

        Example:
            "116.459226,39.827951" → (39.827951, 116.459226)
        """
        parts = position_str.split(",")
        lon = float(parts[0])
        lat = float(parts[1])
        return (lat, lon)

    def _haversine(self, lat1, lon1, lat2, lon2):
        """
        Calculate real-world distance between two GPS points in km.
        """
        R = 6371
        phi1 = math.radians(lat1)
        phi2 = math.radians(lat2)
        d_phi = math.radians(lat2 - lat1)
        d_lam = math.radians(lon2 - lon1)
        a = (math.sin(d_phi / 2) ** 2
             + math.cos(phi1) * math.cos(phi2)
             * math.sin(d_lam / 2) ** 2)
        return R * 2 * math.asin(math.sqrt(a))

    def _nearest_station(self, lat, lon):
        """
        Find the nearest metro station to a GPS point.
        Returns the station dict.
        """
        stations = self._load_subways()

        if not stations:
            return None

        nearest = None
        min_dist = float("inf")

        for station in stations:
            s_lat, s_lon = self._parse_position(station["position"])
            dist = self._haversine(lat, lon, s_lat, s_lon)
            if dist < min_dist:
                min_dist = dist
                nearest = station

        return nearest, min_dist

    def _add_minutes(self, time_str, minutes):
        """
        Add minutes to a time string.
        Example: "14:30" + 45 minutes = "15:15"
        """
        h, m = map(int, time_str.split(":"))
        total = h * 60 + m + int(minutes)
        end_h = (total // 60) % 24
        end_m = total % 60
        return f"{end_h:02d}:{end_m:02d}"

    def goto(self, city, start_coords, end_coords, start_time="00:00", transport_type="walk"):
        """
        Get transport option from one GPS point to another.
        Called by poi_distance() in concept_func.py.

        Args:
            city           : city name e.g. "beijing"
            start_coords   : (lat, lon) of starting place
            end_coords     : (lat, lon) of destination
            start_time     : departure time "HH:MM"
            transport_type : "walk", "metro", or "taxi"

        Returns:
            List with one transport dict containing:
            - type, distance, duration, cost, start_time, end_time
        """
        lat1, lon1 = start_coords
        lat2, lon2 = end_coords

        # Straight-line distance between the two points
        distance_km = self._haversine(lat1, lon1, lat2, lon2)

        if transport_type == "walk":
            # Walking speed: 5 km/h, free
            duration_min = (distance_km / 5) * 60
            cost = 0

        elif transport_type == "taxi":
            # City taxi: 30 km/h average, 13 yuan base + 2.3 per km
            duration_min = (distance_km / 30) * 60
            cost = round(13 + 2.3 * distance_km, 2)

        elif transport_type == "metro":
            # Find nearest stations to start and end
            start_station, walk_to_metro   = self._nearest_station(lat1, lon1)
            end_station,   walk_from_metro = self._nearest_station(lat2, lon2)

            # Metro speed: 35 km/h, flat fare based on distance
            duration_min = (distance_km / 35) * 60
            duration_min += (walk_to_metro / 5) * 60    # walk to station
            duration_min += (walk_from_metro / 5) * 60  # walk from station

            if distance_km < 6:
                cost = 3
            elif distance_km < 12:
                cost = 4
            else:
                cost = 6

        else:
            print(f"[Transportation] Unknown type: {transport_type}")
            return []

        duration_min = round(duration_min)
        end_time = self._add_minutes(start_time, duration_min)
        return [{
            "type":       transport_type,
            "distance":   round(distance_km, 2),
            "duration":   duration_min,
            "cost":       cost,
            "start_time": start_time,
            "end_time":   end_time
        }]   