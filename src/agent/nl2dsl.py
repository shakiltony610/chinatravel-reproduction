import urllib.request
import json
import ast

from src.symbol_verification.concept_func import func_dict

# ── NL2DSL TRANSLATOR ─────────────────────────────────────────────────────────
# This is the neural half of NeSy.
# Qwen reads a natural language query and writes DSL constraint code.
# The DSL executor (Layer 3) then runs that code against plans.
#
# Challenge: Qwen-7B often makes syntax errors.
# Solution: reflexion loop — send errors back to Qwen and ask it to fix.
# The paper uses 5 rounds maximum (we do the same).


# ── PROMPT TEMPLATES ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a travel planning assistant. Your job is to convert natural language travel requirements into Python DSL constraint code.

Available concept functions:
- allactivities(plan): returns ALL activities across all days as a flat list
- dayactivities(plan, day): returns activities for one specific day (day 1, 2, ...)
- activity_type(activity): returns "restaurant", "attraction", "accommodation", "train", or "airplane"
- activity_cost(activity): returns cost of the activity in yuan
- activity_position(activity): returns the place name
- activity_start_time(activity): returns start time as "HH:MM" string
- activity_end_time(activity): returns end time as "HH:MM" string
- activity_time(activity): returns duration in minutes
- activity_tickets(activity): returns number of tickets needed
- restaurant_type(activity, city): returns cuisine type e.g. "Beijing cuisine", "Hot pot"
- attraction_type(activity, city): returns attraction category e.g. "museum", "park"
- accommodation_type(activity, city): returns hotel feature e.g. "Swimming pool", "Free parking"
- people_count(plan): returns number of travelers
- day_count(plan): returns number of days in the trip
- start_city(plan): returns origin city name
- target_city(plan): returns destination city name
- room_count(activity): returns number of rooms booked
- room_type(activity): returns 1 for king bed, 2 for twin beds
- poi_recommend_time(city, poi_name): returns recommended visit time in minutes
- poi_distance(city, poi1, poi2): returns distance between two places in km

DSL Rules:
1. Write valid Python code
2. Always end with a return statement that returns True or False
3. Use only the concept functions listed above
4. The variable "plan" is always available — do not define it yourself
5. Use target_city(plan) when functions need a city argument

Examples:

Requirement: "dining cost should not exceed 500 yuan"
DSL:
dining_cost = 0
for act_i in allactivities(plan):
    if activity_type(act_i) == "restaurant":
        dining_cost = dining_cost + activity_cost(act_i)
return dining_cost <= 500

Requirement: "must visit at least one museum"
DSL:
for act_i in allactivities(plan):
    if activity_type(act_i) == "attraction":
        if attraction_type(act_i, target_city(plan)) == "museum":
            return True
return False

Requirement: "total trip budget must not exceed 3000 yuan"
DSL:
total_cost = 0
for act_i in allactivities(plan):
    total_cost = total_cost + activity_cost(act_i)
return total_cost <= 3000

Requirement: "hotel must have a swimming pool"
DSL:
for act_i in allactivities(plan):
    if activity_type(act_i) == "accommodation":
        if accommodation_type(act_i, target_city(plan)) == "Swimming pool":
            return True
return False

Requirement: "must eat Beijing cuisine"
DSL:
for act_i in allactivities(plan):
    if activity_type(act_i) == "restaurant":
        if restaurant_type(act_i, target_city(plan)) == "Beijing cuisine":
            return True
return False

Requirement: "trip must be 2 days"
DSL:
return day_count(plan) == 2

Requirement: "2 people traveling, need 1 room"
DSL:
for act_i in allactivities(plan):
    if activity_type(act_i) == "accommodation":
        return room_count(act_i) >= 1
return False
"""

TRANSLATE_PROMPT = """Now convert this requirement into DSL code.

Requirement: {requirement}

Output ONLY the DSL code. No explanation. No markdown. No backticks. Just the code."""

REFLEXION_PROMPT = """Your previous DSL code had a syntax error.

Original requirement: {requirement}

Your previous code:
{previous_code}

Error message:
{error}

Fix the syntax error and output ONLY the corrected DSL code. No explanation. No markdown. No backticks."""


# ── NL2DSL CLASS ──────────────────────────────────────────────────────────────
class NL2DSL:
    """
    Translates natural language travel requirements into DSL constraint code.

    Uses Qwen2.5:7B via Ollama with a reflexion loop to fix syntax errors.
    Maximum 5 attempts per requirement (same as the paper).

    Usage:
        translator = NL2DSL()
        constraints = translator.translate("budget 2000 yuan, must visit museum")
        # Returns list of DSL code strings, one per requirement
    """

    def __init__(self, model="qwen2.5:7b", ollama_url="http://localhost:11434", max_retries=5):
        self.model      = model
        self.ollama_url = ollama_url
        self.max_retries = max_retries

    def _call_qwen(self, prompt):
        """
        Call Qwen via Ollama HTTP API.
        Uses urllib — no extra libraries needed.
        Returns the response text.
        """
        url  = f"{self.ollama_url}/api/generate"
        body = json.dumps({
            "model":  self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.1,  # Low temperature = more deterministic output
                "top_p": 0.9
            }
        }).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": "application/json"}
        )

        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result.get("response", "").strip()
        except Exception as e:
            print(f"[NL2DSL] Ollama call failed: {e}")
            return None

    def _check_syntax(self, dsl_code):
        """
        Check if DSL code has valid Python syntax.
        Wraps the code in a function (same as DSLExecutor does)
        and tries to compile it.

        Returns:
            None  — syntax is valid
            str   — error message if syntax is invalid
        """
        indented = "\n".join("    " + line for line in dsl_code.splitlines())
        wrapped  = f"def _check(plan):\n{indented}"

        try:
            ast.parse(wrapped)
            return None  # No error
        except SyntaxError as e:
            return str(e)

    def _extract_dsl(self, text):
        """
        Clean up Qwen's output.
        Removes markdown backticks, extra whitespace, etc.
        """
        if not text:
            return ""

        # Remove markdown code blocks if present
        text = text.strip()
        if text.startswith("```python"):
            text = text[9:]
        if text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]

        return text.strip()

    def translate_one(self, requirement):
        """
        Translate ONE requirement string into ONE DSL constraint.

        Uses reflexion loop — if Qwen generates invalid syntax,
        sends the error back and asks it to fix. Up to max_retries times.

        Args:
            requirement : one constraint in natural language
                          e.g. "dining cost under 500 yuan"

        Returns:
            DSL code string, or None if all attempts failed
        """
        print(f"\n[NL2DSL] Translating: '{requirement}'")

        previous_code = None
        error         = None

        for attempt in range(self.max_retries):
            print(f"[NL2DSL] Attempt {attempt + 1}/{self.max_retries}")

            # Build prompt — use reflexion prompt if we have a previous error
            if previous_code and error:
                prompt = SYSTEM_PROMPT + "\n\n" + REFLEXION_PROMPT.format(
                    requirement   = requirement,
                    previous_code = previous_code,
                    error         = error
                )
            else:
                prompt = SYSTEM_PROMPT + "\n\n" + TRANSLATE_PROMPT.format(
                    requirement = requirement
                )

            # Call Qwen
            response = self._call_qwen(prompt)

            if not response:
                print(f"[NL2DSL] No response from Qwen on attempt {attempt + 1}")
                continue

            # Clean up the response
            dsl_code = self._extract_dsl(response)

            if not dsl_code:
                print(f"[NL2DSL] Empty DSL code on attempt {attempt + 1}")
                continue

            # Check syntax
            syntax_error = self._check_syntax(dsl_code)

            if syntax_error is None:
                # Valid syntax — return it
                print(f"[NL2DSL] Valid DSL generated on attempt {attempt + 1}")
                print(f"[NL2DSL] DSL:\n{dsl_code}")
                return dsl_code
            else:
                # Syntax error — save for reflexion
                print(f"[NL2DSL] Syntax error on attempt {attempt + 1}: {syntax_error}")
                previous_code = dsl_code
                error         = syntax_error

        print(f"[NL2DSL] Failed after {self.max_retries} attempts")
        return None

    def translate(self, query):
        """
        Translate a full user query into a list of DSL constraints.

        First asks Qwen to split the query into individual requirements,
        then translates each one separately.

        Args:
            query : full user query string
                    e.g. "I want Beijing cuisine, budget 2000 yuan, visit a museum"

        Returns:
            List of DSL code strings (one per requirement)
        """
        print(f"\n[NL2DSL] Full query: '{query}'")

        # Step 1: Ask Qwen to extract individual requirements
        split_prompt = f"""Extract the individual travel constraints from this query.
Output each constraint on a separate line, numbered.
Be specific and concrete.
Do not add constraints that are not mentioned.

Query: {query}

Constraints (one per line):"""

        response = self._call_qwen(split_prompt)

        if not response:
            print("[NL2DSL] Failed to extract requirements")
            return []

        # Parse the numbered list
        lines = response.strip().split("\n")
        requirements = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Remove numbering like "1.", "1)", "- ", etc.
            for prefix in ["1.", "2.", "3.", "4.", "5.", "1)", "2)", "3)", "4)", "5)", "- ", "* "]:
                if line.startswith(prefix):
                    line = line[len(prefix):].strip()
                    break
            if line:
                requirements.append(line)

        print(f"[NL2DSL] Extracted {len(requirements)} requirements: {requirements}")

        # Step 2: Translate each requirement to DSL
        constraints = []
        for req in requirements:
            dsl = self.translate_one(req)
            if dsl:
                constraints.append(dsl)

        print(f"\n[NL2DSL] Successfully translated {len(constraints)}/{len(requirements)} requirements")
        return constraints