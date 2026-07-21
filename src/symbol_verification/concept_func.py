from src.environment.tools.restaurants import Restaurants
from src.environment.tools.attractions import Attractions
from src.environment.tools.accommodations import Accommodations
from src.environment.tools.transportation import Transportation
from src.environment.tools.poi import Poi

# ── SINGLETON TOOL INSTANCES ──────────────────────────────────────────────────
# We create one instance of each tool at module level.
# This means they are created ONCE when this file is first imported,
# and reused for every concept function call after that.
# Their internal caches keep data in memory — no repeated disk reads.
_restaurants    = Restaurants()
_attractions    = Attractions()
_accommodations = Accommodations()
_transportation = Transportation()
_poi            = Poi()

# ── CITY LIST ─────────────────────────────────────────────────────────────────
# Used by intercity transport functions to identify city names
# in station name strings like "Shanghai Hongqiao Railway Station"
CITY_NAMES = [
    "shanghai", "beijing", "shenzhen", "guangzhou",
    "chongqing", "chengdu", "hangzhou", "wuhan", "nanjing", "suzhou"
]


# ═════════════════════════════════════════════════════════════════════════════
# GROUP 1 — PLAN-LEVEL FUNCTIONS
# These read metadata about the whole trip plan.
# ═════════════════════════════════════════════════════════════════════════════

def day_count(plan):
    """
    Number of overnight destination days — i.e. days that have an
    accommodation booking.  The departure day (which has only a return
    train) is NOT counted, so a "2-day trip" with itinerary entries
    [day1_with_hotel, day2_with_hotel, day3_return_only] correctly
    returns 2.
    """
    return sum(
        1 for day in plan["itinerary"]
        if any(a.get("type") == "accommodation" for a in day["activities"])
    )


def people_count(plan):
    """Number of travelers."""
    return plan["people_number"]


def start_city(plan):
    """The city the trip departs from."""
    return plan["start_city"]


def target_city(plan):
    """The destination city."""
    return plan["target_city"].title()


def allactivities(plan):
    """
    Return all activities across every day as one flat list.
    Flattens the nested itinerary structure into a simple list.
    """
    activity_list = []
    for day in plan["itinerary"]:
        for act in day["activities"]:
            activity_list.append(act)
    return activity_list


def allactivities_count(plan):
    """Total number of activities across all days."""
    count = 0
    for day in plan["itinerary"]:
        count += len(day["activities"])
    return count


def dayactivities(plan, day):
    """
    All activities on one specific day.
    Day 1 = index 0, Day 2 = index 1, etc.
    """
    activity_list = []
    for act in plan["itinerary"][day - 1]["activities"]:
        activity_list.append(act)
    return activity_list


# ═════════════════════════════════════════════════════════════════════════════
# GROUP 2 — ACTIVITY ATTRIBUTE FUNCTIONS
# Each reads ONE property from a single activity dict.
# These are the atoms — tiny functions combined to express any constraint.
# ═════════════════════════════════════════════════════════════════════════════

def activity_cost(activity):
    """
    Cost of the activity itself, not including transport.
    Example: restaurant meal cost, attraction entry fee.
    """
    return activity.get("cost", 0)


def activity_price(activity):
    """Per-person entry price for the venue."""
    return activity.get("price", 0)


def activity_type(activity):
    """
    Category of the activity.
    Values: "restaurant", "attraction", "accommodation", "train", "airplane"
    """
    return activity.get("type", "")


def activity_position(activity):
    """
    Name of the place where the activity happens.
    Returns empty string for intercity transport (train/airplane)
    because they don't have a single position.
    """
    if activity.get("type") in {"airplane", "train"}:
        return ""
    return activity.get("position", "")


def activity_start_time(activity):
    """When the activity begins. Returns "HH:MM" string."""
    return activity.get("start_time")


def activity_end_time(activity):
    """When the activity ends. Returns "HH:MM" string."""
    return activity.get("end_time")


def activity_time(activity):
    """
    Duration of the activity in minutes.
    Calculates by subtracting start_time from end_time.
    Returns -1 if time information is missing.
    """
    start_time = activity.get("start_time")
    end_time   = activity.get("end_time")

    if start_time and end_time:
        st_h, st_m = map(int, start_time.split(":"))
        ed_h, ed_m = map(int, end_time.split(":"))
        return (ed_h - st_h) * 60 + (ed_m - st_m)
    return -1


def activity_tickets(activity):
    """Number of tickets needed for this activity."""
    return activity.get("tickets", 0)


def activity_transports(activity):
    """
    List of transport legs taken to reach this activity.
    Each leg is a dict with type, distance, duration, cost, start_time, end_time.
    """
    return activity.get("transports", [])


# ═════════════════════════════════════════════════════════════════════════════
# GROUP 3 — POI & TYPE FUNCTIONS
# These bridge the symbolic constraint world with the real database.
# They answer: what type is this restaurant? how far apart are these two places?
# ═════════════════════════════════════════════════════════════════════════════

def restaurant_type(activity, city):
    """
    Cuisine type of a restaurant, looked up from the database.
    Example: "Beijing cuisine", "Hot pot", "Japanese"
    Returns "empty" if restaurant not found.
    """
    position = activity_position(activity)
    if not position:
        return "empty"

    result = _restaurants.select(city, key="name", func=lambda x: x == position)

    if not result.empty:
        cuisine = result.iloc[0]["cuisine"]
        return str(cuisine) if cuisine else "empty"
    return "empty"


def attraction_type(activity, city):
    """
    Category of an attraction, looked up from the database.
    Example: "museum", "park", "historical site", "natural scenery"
    Returns empty string if not found.
    """
    position = activity_position(activity)
    if not position:
        return ""

    result = _attractions.select(city, key="name", func=lambda x: x == position)

    if not result.empty:
        attr_type = result.iloc[0]["type"]
        return str(attr_type) if attr_type else ""
    return ""


def accommodation_type(activity, city):
    """
    Feature type of a hotel, looked up from the database.
    Example: "Swimming pool", "Free parking", "Robot Service"
    Returns empty string if not found.
    """
    position = activity_position(activity)
    if not position:
        return ""

    result = _accommodations.select(city, key="name", func=lambda x: x == position)

    if not result.empty:
        hotel_type = result.iloc[0]["featurehoteltype"]
        return str(hotel_type) if hotel_type else ""
    return ""


def poi_recommend_time(city, poi_name):
    """
    Recommended visit duration at an attraction, in minutes.
    Uses the recommendmintime column from attractions data.
    Returns 60 minutes as default if not found.
    """
    result = _attractions.select(city, key="name", func=lambda x: x == poi_name)

    if not result.empty:
        recommend_min = result.iloc[0].get("recommendmintime", 1)
        return int(recommend_min) * 60
    return 60


def poi_distance(city, poi1, poi2, start_time="00:00", transport_type="walk"):
    """
    Distance between two named places, in km.
    Looks up GPS coordinates for both, then calculates real distance.

    This is how concept_func.py bridges names → coordinates → distance.

    Example:
        poi_distance("beijing", "The Palace Museum", "Siji Minfu")
        → 1.55 (km)
    """
    coords1 = _poi.get_coordinates(city, poi1)
    coords2 = _poi.get_coordinates(city, poi2)

    if not coords1 or not coords2:
        return 0

    result = _transportation.goto(city, coords1, coords2, start_time, transport_type)

    if result:
        return result[0]["distance"]
    return 0


# ═════════════════════════════════════════════════════════════════════════════
# GROUP 4 — TRANSPORT FUNCTIONS
# Read properties of transport between activities.
# Two families: innercity (metro/taxi/walk) and intercity (train/airplane).
# ═════════════════════════════════════════════════════════════════════════════

def innercity_transport_cost(transports, mode=None):
    """
    Total cost of inner-city travel to reach an activity.
    If mode is given, only sum that transport type.
    If mode is None, sum all legs.
    """
    cost = 0
    for transport in transports:
        if mode is None or transport.get("type") == mode:
            cost += transport.get("cost", 0)
    return cost


def innercity_transport_price(transports):
    """Base price of inner-city transport before group adjustments."""
    price = 0
    for transport in transports:
        price += transport.get("price", transport.get("cost", 0))
    return price


def innercity_transport_distance(transports, mode=None):
    """
    Total distance traveled to reach an activity, in km.
    Optionally filter by transport mode.
    """
    distance = 0
    for transport in transports:
        if mode is None or transport.get("type") == mode:
            distance += transport.get("distance", 0)
    return distance


def innercity_transport_time(transports):
    """
    Total time spent traveling to reach an activity, in minutes.
    Sums duration across all transport legs.
    """
    def calc_delta(end_time, start_time):
        h1, m1 = map(int, end_time.split(":"))
        h2, m2 = map(int, start_time.split(":"))
        return (h1 - h2) * 60 + (m1 - m2)

    total = 0
    for transport in transports:
        if "end_time" in transport and "start_time" in transport:
            total += calc_delta(transport["end_time"], transport["start_time"])
        elif "duration" in transport:
            total += transport["duration"]
    return total


def innercity_transport_type(transports):
    """
    Mode of transport used: "walk", "metro", or "taxi".
    Reads from the type field of the transport leg.
    """
    if len(transports) == 1:
        return transports[0].get("type", "")
    elif len(transports) > 1:
        return transports[1].get("type", "")
    return ""


def innercity_transport_start_time(transports):
    """When you depart for the next activity."""
    if transports:
        return transports[0].get("start_time", "")
    return ""


def innercity_transport_end_time(transports):
    """When you arrive at the activity."""
    if transports:
        return transports[-1].get("end_time", "")
    return ""


def metro_tickets(transports):
    """Number of metro tickets needed."""
    for transport in transports:
        if transport.get("type") == "metro":
            return transport.get("tickets", 1)
    return 0


def taxi_cars(transports):
    """Number of taxi cars needed for the group."""
    for transport in transports:
        if transport.get("type") == "taxi":
            return transport.get("cars", 1)
    return 0


def room_count(activity):
    """Number of hotel rooms booked."""
    return activity.get("rooms", 0)


def room_type(activity):
    """
    Hotel room type.
    1 = single large bed (king/queen)
    2 = twin beds (two single beds)
    """
    return activity.get("room_type", 0)


def intercity_transport_type(activity):
    """Whether cross-city travel is train or airplane."""
    return activity.get("type", "")


def intercity_transport_origin(activity):
    """
    Which city the cross-city journey departs from.
    Searches for city names inside the "start" field.
    Example: "Shanghai Hongqiao Railway Station" → "shanghai"
    """
    start = str(activity.get("start", activity.get("From", ""))).lower()
    for city in CITY_NAMES:
        if city in start:
            return city
    return ""


def intercity_transport_destination(activity):
    """
    Which city the cross-city journey arrives at.
    Searches for city names inside the "end" field.
    Example: "Beijing South Railway Station" → "beijing"
    """
    end = str(activity.get("end", activity.get("To", ""))).lower()
    for city in CITY_NAMES:
        if city in end:
            return city
    return ""


# ═════════════════════════════════════════════════════════════════════════════
# FUNC_DICT — THE DISPATCH TABLE
# This is how the DSL executor calls concept functions by name.
# When DSL code says activity_cost(act), the executor looks up
# func_dict["activity_cost"] and calls it.
# Every concept function MUST be registered here.
# ═════════════════════════════════════════════════════════════════════════════

func_dict = {
    # Group 1 — Plan level
    "day_count":              day_count,
    "people_count":           people_count,
    "start_city":             start_city,
    "target_city":            target_city,
    "allactivities":          allactivities,
    "allactivities_count":    allactivities_count,
    "dayactivities":          dayactivities,

    # Group 2 — Activity attributes
    "activity_cost":          activity_cost,
    "activity_price":         activity_price,
    "activity_type":          activity_type,
    "activity_position":      activity_position,
    "activity_start_time":    activity_start_time,
    "activity_end_time":      activity_end_time,
    "activity_time":          activity_time,
    "activity_tickets":       activity_tickets,
    "activity_transports":    activity_transports,

    # Group 3 — POI and types
    "restaurant_type":        restaurant_type,
    "attraction_type":        attraction_type,
    "accommodation_type":     accommodation_type,
    "poi_recommend_time":     poi_recommend_time,
    "poi_distance":           poi_distance,

    # Group 4 — Transport
    "innercity_transport_cost":       innercity_transport_cost,
    "innercity_transport_price":      innercity_transport_price,
    "innercity_transport_distance":   innercity_transport_distance,
    "innercity_transport_time":       innercity_transport_time,
    "innercity_transport_type":       innercity_transport_type,
    "innercity_transport_start_time": innercity_transport_start_time,
    "innercity_transport_end_time":   innercity_transport_end_time,
    "metro_tickets":                  metro_tickets,
    "taxi_cars":                      taxi_cars,
    "room_count":                     room_count,
    "room_type":                      room_type,
    "intercity_transport_type":       intercity_transport_type,
    "intercity_transport_origin":     intercity_transport_origin,
    "intercity_transport_destination": intercity_transport_destination,
}