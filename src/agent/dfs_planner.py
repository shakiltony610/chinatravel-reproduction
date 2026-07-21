import re
import time as time_module

import urllib.request
import json

from src.environment.tools.restaurants import Restaurants
from src.environment.tools.attractions import Attractions
from src.environment.tools.accommodations import Accommodations
from src.environment.tools.intercity_transport import IntercityTransport
from src.environment.tools.transportation import Transportation
from src.environment.tools.poi import Poi
from src.symbol_verification.dsl_executor import DSLExecutor

class DFSPlanner:

    def __init__(self, model="qwen2.5:7b", ollama_url="http://localhost:11434", max_time_seconds=300):
        self.restaurants    = Restaurants()
        self.attractions    = Attractions()
        self.accommodations = Accommodations()
        self.intercity      = IntercityTransport()
        self.transportation = Transportation()
        self.poi            = Poi()
        self.executor       = DSLExecutor()
        self.model          = model
        self.ollama_url     = ollama_url
        self.max_time_seconds = max_time_seconds
        self._start_time    = None

    def _call_qwen(self, prompt):
        url  = f"{self.ollama_url}/api/generate"
        body = json.dumps({
            "model":   self.model,
            "prompt":  prompt,
            "stream":  False,
            "options": {"temperature": 0.3, "top_p": 0.9}
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result.get("response", "").strip()
        except Exception as e:
            print(f"[DFSPlanner] Qwen call failed: {e}")
            return ""

    # ── PLAN STATE HELPERS ────────────────────────────────────────────────────

    def _current_day(self, plan):
        if not plan["itinerary"]:
            return 1
        return len(plan["itinerary"])

    def _current_time(self, plan):
        if not plan["itinerary"]:
            return "08:00"
        for act in reversed(plan["itinerary"][-1]["activities"]):
            t = act.get("end_time")
            if t:
                return t
        return "08:00"

    def _has_arrived(self, plan):
        for day in plan["itinerary"]:
            for act in day["activities"]:
                if act.get("type") in {"train", "airplane"}:
                    if plan["target_city"].lower() in str(act.get("end", act.get("To", ""))).lower():
                        return True
        return False

    def _has_meal_today(self, plan, meal_type):
        if not plan["itinerary"]:
            return False
        for act in plan["itinerary"][-1]["activities"]:
            if act.get("type") == "restaurant":
                h = int(act.get("start_time", "00:00").split(":")[0])
                if meal_type == "breakfast" and 5  <= h < 10: return True
                if meal_type == "lunch"     and 11 <= h < 15: return True
                if meal_type == "dinner"    and 17 <= h < 22: return True
        return False

    def _has_accommodation_today(self, plan):
        if not plan["itinerary"]:
            return False
        for act in plan["itinerary"][-1]["activities"]:
            if act.get("type") == "accommodation":
                return True
        return False

    # ── CONSTRAINT HELPERS ────────────────────────────────────────────────────

    def _get_cuisine_requirement(self, constraints):
        """Extract cuisine type string from a restaurant_type constraint, e.g. 'Beijing cuisine'."""
        for c in constraints:
            if "restaurant_type" in c and "==" in c:
                m = re.search(r'==\s*["\']([^"\']+)["\']', c)
                if m:
                    return m.group(1)
        return None

    def _get_budget_limit(self, constraints):
        """Extract numeric budget ceiling from a total_cost / activity_cost constraint."""
        for c in constraints:
            if ("total_cost" in c or "activity_cost" in c) and "<=" in c:
                m = re.search(r'<=\s*(\d+(?:\.\d+)?)', c)
                if m:
                    return float(m.group(1))
        return None

    def _current_cost(self, plan):
        """Sum of all activity costs accumulated so far."""
        return sum(
            float(a.get("cost", 0))
            for day in plan["itinerary"]
            for a in day["activities"]
        )

    def _visited_pois(self, plan):
        """Set of venue names already in the plan (excludes transport legs)."""
        visited = set()
        for day in plan["itinerary"]:
            for act in day["activities"]:
                pos = act.get("position", "")
                if pos:
                    visited.add(pos)
        return visited

    # ── NEXT ACTIVITY TYPE ────────────────────────────────────────────────────

    def _get_next_activity_type(self, plan, query):
        """
        Rule-based scheduler.  Decides what the next activity should be based on
        current day, current time, and what has already been done today.

        FIX (Bug 1): return transport is triggered when we are on the LAST day
        AND the hotel for that day has already been booked — NOT by creating a
        phantom "day N+1".  This keeps day_count == plan["days"].
        """
        current_day = self._current_day(plan)
        h           = int(self._current_time(plan).split(":")[0])

        # ── Intercity arrival — first thing on day 1
        if current_day == 1 and not self._has_arrived(plan):
            return "intercity_transport_go"

        # ── Return journey — triggered once last-day hotel is booked
        #    (was: current_day > plan["days"] — created a phantom day 3)
        if current_day == plan["days"] and self._has_accommodation_today(plan):
            return "intercity_transport_return"

        # ── Meals — strict time windows
        if h < 10  and not self._has_meal_today(plan, "breakfast"): return "restaurant"
        if 11 <= h < 15 and not self._has_meal_today(plan, "lunch"):    return "restaurant"
        if 17 <= h < 21 and not self._has_meal_today(plan, "dinner"):   return "restaurant"

        # ── Go to hotel after dinner or if very late
        if self._has_meal_today(plan, "dinner") and not self._has_accommodation_today(plan):
            return "accommodation"
        if h >= 21 and not self._has_accommodation_today(plan):
            return "accommodation"

        # ── Visit attractions during the day
        if h < 17:
            return "attraction"

        return "accommodation"

    # ── LLM POI RANKING ───────────────────────────────────────────────────────

    def _rank_pois(self, candidates, query, plan, poi_type):
        if len(candidates) <= 1:
            return [row for _, row in candidates.iterrows()]

        names  = candidates["name"].head(15).tolist()
        prompt = f"""Travel assistant. User wants: {query}
Day {self._current_day(plan)}, time {self._current_time(plan)}.
Rank these {poi_type} options best-first for this user:
{chr(10).join(f'{i+1}. {n}' for i, n in enumerate(names))}
Output ONLY names, one per line, no numbers, no explanation."""

        response = self._call_qwen(prompt)
        if not response:
            return [row for _, row in candidates.head(10).iterrows()]

        ranked_names = [line.strip() for line in response.split("\n") if line.strip()]
        ranked = []
        for name in ranked_names:
            match = candidates[candidates["name"] == name]
            if not match.empty:
                ranked.append(match.iloc[0])
        for _, row in candidates.iterrows():
            if row["name"] not in ranked_names:
                ranked.append(row)
        return ranked[:10]

    # ── ADD / REMOVE ──────────────────────────────────────────────────────────

    def _add_activity(self, plan, activity):
        if not plan["itinerary"]:
            plan["itinerary"].append({"day": 1, "activities": []})
        plan["itinerary"][-1]["activities"].append(activity)

    def _remove_last_activity(self, plan):
        if plan["itinerary"] and plan["itinerary"][-1]["activities"]:
            plan["itinerary"][-1]["activities"].pop()
            if not plan["itinerary"][-1]["activities"]:
                plan["itinerary"].pop()

    def _add_minutes(self, time_str, minutes):
        h, m  = map(int, time_str.split(":"))
        total = h * 60 + m + int(minutes)
        return f"{(total//60)%24:02d}:{total%60:02d}"

    # ── BUILD ACTIVITIES ──────────────────────────────────────────────────────

    def _build_restaurant_activity(self, row, plan):
        start = self._add_minutes(self._current_time(plan), 15)
        end   = self._add_minutes(start, 60)
        return {
            "type":      "restaurant",
            "position":  str(row["name"]),
            "cost":      float(row.get("price", 0)) * plan["people_number"],
            "price":     float(row.get("price", 0)),
            "start_time": start,
            "end_time":   end,
            "tickets":   plan["people_number"]
        }

    def _build_attraction_activity(self, row, plan):
        start = self._add_minutes(self._current_time(plan), 15)
        mins  = max(90, int(row.get("recommendmintime", 1)) * 60)
        end   = self._add_minutes(start, mins)
        return {
            "type":      "attraction",
            "position":  str(row["name"]),
            "cost":      float(row.get("price", 0)) * plan["people_number"],
            "price":     float(row.get("price", 0)),
            "start_time": start,
            "end_time":   end,
            "tickets":   plan["people_number"]
        }

    def _build_hotel_activity(self, row, plan):
        return {
            "type":      "accommodation",
            "position":  str(row["name"]),
            "cost":      float(row.get("price", 0)),
            "price":     float(row.get("price", 0)),
            "start_time": "22:00",
            "end_time":   "08:00",
            "rooms":     max(1, plan["people_number"] // max(1, int(row.get("numbed", 1)))),
            "room_type": int(row.get("numbed", 1))
        }

    # ── VALIDATE ──────────────────────────────────────────────────────────────

    def _validate(self, plan, constraints):
        if not constraints:
            return True
        result = self.executor.validate_plan(plan, constraints)
        return result["score"] >= 1.0

    # ── DFS ───────────────────────────────────────────────────────────────────

    def _dfs(self, plan, query, constraints, depth=0):
        # Time budget
        if time_module.time() - self._start_time > self.max_time_seconds:
            return False, plan

        # Depth guard
        if depth > 60:
            return False, plan

        # ── FIX (Bug 3): Early budget pruning ─────────────────────────────
        budget = self._get_budget_limit(constraints)
        if budget is not None and self._current_cost(plan) > budget:
            return False, plan

        next_type = self._get_next_activity_type(plan, query)
        print(f"[DFS depth={depth}] Next: {next_type}, day={self._current_day(plan)}, time={self._current_time(plan)}")

        # ── INTERCITY GO ───────────────────────────────────────────────────
        if next_type == "intercity_transport_go":
            options = self.intercity.select(plan["start_city"], plan["target_city"], "train",    "06:00")
            if not options:
                options = self.intercity.select(plan["start_city"], plan["target_city"], "airplane", "06:00")

            for opt in options[:5]:
                activity = {
                    "type":       "train" if opt.get("TrainID") else "airplane",
                    "position":   "",
                    "start":      opt.get("From", ""),
                    "end":        opt.get("To", ""),
                    "start_time": opt.get("BeginTime", ""),
                    "end_time":   opt.get("EndTime", ""),
                    "cost":       float(opt.get("Cost", 0)) * plan["people_number"],
                    "tickets":    plan["people_number"]
                }
                if not plan["itinerary"]:
                    plan["itinerary"].append({"day": 1, "activities": []})
                plan["itinerary"][-1]["activities"].append(activity)
                success, result = self._dfs(plan, query, constraints, depth + 1)
                if success:
                    return True, result
                self._remove_last_activity(plan)
            return False, plan

        # ── INTERCITY RETURN ───────────────────────────────────────────────
        if next_type == "intercity_transport_return":
            options = self.intercity.select(plan["target_city"], plan["start_city"], "train",    "10:00")
            if not options:
                options = self.intercity.select(plan["target_city"], plan["start_city"], "airplane", "10:00")

            for opt in options[:5]:
                activity = {
                    "type":       "train" if opt.get("TrainID") else "airplane",
                    "position":   "",
                    "start":      opt.get("From", ""),
                    "end":        opt.get("To", ""),
                    "start_time": opt.get("BeginTime", ""),
                    "end_time":   opt.get("EndTime", ""),
                    "cost":       float(opt.get("Cost", 0)) * plan["people_number"],
                    "tickets":    plan["people_number"]
                }
                # Add return to CURRENT (last real) day — no phantom "day 3"
                plan["itinerary"][-1]["activities"].append(activity)
                if self._validate(plan, constraints):
                    return True, plan
                plan["itinerary"][-1]["activities"].pop()
            return False, plan

        # ── RESTAURANT ─────────────────────────────────────────────────────
        if next_type == "restaurant":
            # Pre-filter by cuisine if constraint demands it
            cuisine = self._get_cuisine_requirement(constraints)
            if cuisine:
                candidates = self.restaurants.select(
                    plan["target_city"], key="cuisine",
                    func=lambda x: str(x).lower() == cuisine.lower()
                )
                if candidates.empty:
                    candidates = self.restaurants.select(plan["target_city"], key="name", func=lambda x: True)
            else:
                candidates = self.restaurants.select(plan["target_city"], key="name", func=lambda x: True)

            # Deduplicate: remove already-visited restaurants
            visited = self._visited_pois(plan)
            deduped = candidates[~candidates["name"].isin(visited)]
            if not deduped.empty:
                candidates = deduped

            ranked = self._rank_pois(candidates, query, plan, "restaurant")
            for row in ranked[:5]:
                activity = self._build_restaurant_activity(row, plan)
                self._add_activity(plan, activity)
                success, result = self._dfs(plan, query, constraints, depth + 1)
                if success:
                    return True, result
                self._remove_last_activity(plan)
            return False, plan

        # ── ATTRACTION ─────────────────────────────────────────────────────
        if next_type == "attraction":
            candidates = self.attractions.select(plan["target_city"], key="name", func=lambda x: True)

            # Deduplicate: remove already-visited attractions
            visited = self._visited_pois(plan)
            deduped = candidates[~candidates["name"].isin(visited)]
            if not deduped.empty:
                candidates = deduped

            ranked = self._rank_pois(candidates, query, plan, "attraction")
            for row in ranked[:5]:
                activity = self._build_attraction_activity(row, plan)
                self._add_activity(plan, activity)
                success, result = self._dfs(plan, query, constraints, depth + 1)
                if success:
                    return True, result
                self._remove_last_activity(plan)
            return False, plan

        # ── ACCOMMODATION ──────────────────────────────────────────────────
        if next_type == "accommodation":
            candidates = self.accommodations.select(plan["target_city"], key="name", func=lambda x: True)
            ranked     = self._rank_pois(candidates, query, plan, "accommodation")

            for row in ranked[:5]:
                activity = self._build_hotel_activity(row, plan)
                self._add_activity(plan, activity)

                # ── FIX (Bug 1): only advance to a new day when NOT on the last day.
                #    After the last hotel, _get_next_activity_type already returns
                #    "intercity_transport_return" — no phantom day 3 needed.
                is_last_day = len(plan["itinerary"]) >= plan["days"]
                if not is_last_day:
                    plan["itinerary"].append({
                        "day": len(plan["itinerary"]) + 1,
                        "activities": []
                    })

                success, result = self._dfs(plan, query, constraints, depth + 1)
                if success:
                    return True, result

                # Backtrack: pop empty next-day (if we created one), then the hotel
                if not is_last_day and plan["itinerary"] and not plan["itinerary"][-1]["activities"]:
                    plan["itinerary"].pop()
                self._remove_last_activity(plan)

            return False, plan

        return False, plan

    # ── PUBLIC API ────────────────────────────────────────────────────────────

    def plan_trip(self, query, start_city, target_city, days, people_number, constraints=None):
        """
        Build a full multi-day travel plan using DFS + LLM ranking.

        Args:
            query         : user's natural language query
            start_city    : origin city e.g. "shanghai"
            target_city   : destination city e.g. "beijing"
            days          : number of days in destination
            people_number : number of travelers
            constraints   : list of DSL constraint strings (from NL2DSL)

        Returns:
            Plan dict if found, None otherwise
        """
        print(f"\n[DFSPlanner] Planning: {start_city} → {target_city}, {days} days, {people_number} people")

        plan = {
            "start_city":    start_city,
            "target_city":   target_city,
            "days":          days,
            "people_number": people_number,
            "itinerary":     []
        }

        self._start_time = time_module.time()
        constraints      = constraints or []

        success, result = self._dfs(plan, query, constraints)
        elapsed         = time_module.time() - self._start_time
        print(f"\n[DFSPlanner] Took {elapsed:.1f}s, success={success}")

        # Clean up empty trailing day if present
        if result and result["itinerary"] and not result["itinerary"][-1]["activities"]:
            result["itinerary"].pop()

        # Sort each day's activities by start_time so return train
        # (e.g. 14:00) appears before dinner (17:45) and hotel (22:00)
        if result:
            for day in result["itinerary"]:
                day["activities"].sort(key=lambda a: a.get("start_time", "99:99"))

        return result if success else None