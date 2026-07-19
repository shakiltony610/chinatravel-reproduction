import json
from pathlib import Path

# ── PATH SETUP ────────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parents[3]
DATA_DIR = BASE_DIR / "data" / "intercity_transport"


# ── INTERCITY TRANSPORT CLASS ─────────────────────────────────────────────────
class IntercityTransport:
    """
    Loads train and flight data between cities.

    Train data: one JSON file per route
        data/intercity_transport/train/from_X_to_Y.json
        Fields: TrainID, TrainType, From, To, BeginTime, EndTime, Duration, Cost

    Airplane data: one JSONL file containing ALL flights
        data/intercity_transport/airplane.jsonl
    """

    def __init__(self):
        self._cache = {}

    def _load_all_trains(self):
        """
        Load ALL train records from ALL route files into one flat list.
        We do this because filenames are garbled on Windows.
        Instead of matching by filename, we match by content.
        """
        cache_key = "all_trains"

        if cache_key in self._cache:
            return self._cache[cache_key]

        train_dir = DATA_DIR / "train"

        if not train_dir.exists():
            print(f"[Train] Train folder not found at: {train_dir}")
            return []

        all_records = []

        # Loop through every JSON file in the train folder
        for file_path in train_dir.iterdir():
            if file_path.suffix == ".json":
                try:
                    with open(file_path, "r", encoding="utf-8") as f:
                        records = json.load(f)
                    # Each file is a list of train records
                    if isinstance(records, list):
                        all_records.extend(records)
                    else:
                        all_records.append(records)
                except Exception as e:
                    print(f"[Train] Could not read {file_path.name}: {e}")

        self._cache[cache_key] = all_records
        print(f"[Train] Loaded {len(all_records)} total train records")
        return all_records

    def _load_airplane(self):
        """
        Load ALL flight records from the single JSONL file.
        JSONL = one JSON record per line.
        """
        cache_key = "airplane_all"

        if cache_key in self._cache:
            return self._cache[cache_key]

        file_path = DATA_DIR / "airplane.jsonl"

        if not file_path.exists():
            print(f"[Airplane] File not found at: {file_path}")
            return []

        data = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    record = json.loads(line)
                    data.append(record)

        self._cache[cache_key] = data
        print(f"[Airplane] Loaded {len(data)} total flights")
        return data

    def select(self, from_city, to_city, transport_type, earliest_leave_time="00:00"):
        """
        Find available transport between two cities.

        Args:
            from_city           : departure city e.g. "shanghai"
            to_city             : arrival city e.g. "beijing"
            transport_type      : "train" or "airplane"
            earliest_leave_time : only return options at or after this time

        Returns:
            List of matching transport records

        Example:
            t.select("shanghai", "beijing", "train", "08:00")
        """
        from_city = from_city.lower()
        to_city   = to_city.lower()

        # Load the right dataset
        if transport_type == "train":
            data = self._load_all_trains()
            from_field = "From"
            to_field   = "To"
            time_field = "BeginTime"

        elif transport_type == "airplane":
            data = self._load_airplane()
            # We will check field names after peeking
            from_field = "From"
            to_field   = "To"
            time_field = "BeginTime"

        else:
            print(f"[IntercityTransport] Unknown type: {transport_type}")
            return []

        results = []
        for item in data:
            # Check if from_city appears in the From field
            item_from = str(item.get(from_field, "")).lower()
            item_to   = str(item.get(to_field,   "")).lower()
            depart    = str(item.get(time_field,  "00:00"))

            # City name must appear somewhere in the station name
            # e.g. "shanghai" is in "Shanghai Hongqiao Railway Station"
            if (from_city in item_from
                    and to_city in item_to
                    and depart >= earliest_leave_time):
                results.append(item)

        return results

    def peek(self, transport_type="train", from_city="wuhan", to_city="shenzhen"):
        """
        Print one raw record to understand the data structure.
        Developer tool — helps see exact field names.
        """
        if transport_type == "train":
            data = self._load_all_trains()
        else:
            data = self._load_airplane()

        if not data:
            print("No data found.")
            return

        print(f"\nFirst {transport_type} record:")
        print(json.dumps(data[0], ensure_ascii=False, indent=2))