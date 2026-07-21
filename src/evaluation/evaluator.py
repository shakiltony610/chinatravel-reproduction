"""
ChinaTravel Evaluation — Layer 6
=================================
Implements DR, EPR, LPR, and C-LPR as defined in the ChinaTravel paper
(ICLR 2026, "ChinaTravel: A Real-World Benchmark for Language Agents in
Chinese Travel Planning").

Metric definitions
------------------
DR   — Delivery Rate          : fraction of queries where any plan is returned
EPR  — Environmental Pass Rate: fixed structural constraints (independent of
                                 the user's query)
LPR  — Logical Pass Rate      : user-specific DSL constraints (from NL2DSL)
C-LPR— Conditional LPR        : LPR score, but a plan's logical contribution
                                 is zeroed when it fails any environmental check

EPR and LPR each have two variants:
  *-micro : mean fraction of constraints passed per plan, averaged over queries
  *-macro : fraction of queries where ALL constraints of that type pass

C-LPR formula (from paper):
  C-LPR = (∑_p  𝟙[Env passes for p]  ·  ∑_c 𝟙[c passes for p])  /  ∑_p |C_p|
"""

from src.symbol_verification.dsl_executor import DSLExecutor


def _hhmm_to_min(t: str) -> int:
    try:
        h, m = map(int, t.split(":"))
        return h * 60 + m
    except Exception:
        return -1


class ChinaTravelEvaluator:

    def __init__(self):
        self.executor = DSLExecutor()

    # ── ENVIRONMENTAL CONSTRAINTS (EPR) ───────────────────────────────────────

    def _env_has_outbound_transport(self, plan):
        target = plan["target_city"].lower()
        for day in plan["itinerary"]:
            for act in day["activities"]:
                if act.get("type") in {"train", "airplane"}:
                    dest = str(act.get("end", act.get("To", ""))).lower()
                    if target in dest:
                        return True
        return False

    def _env_has_return_transport(self, plan):
        origin = plan["start_city"].lower()
        for day in plan["itinerary"]:
            for act in day["activities"]:
                if act.get("type") in {"train", "airplane"}:
                    dest = str(act.get("end", act.get("To", ""))).lower()
                    if origin in dest:
                        return True
        return False

    def _env_has_daily_accommodation(self, plan):
        nights_with_hotel = sum(
            1 for day in plan["itinerary"]
            if any(a.get("type") == "accommodation" for a in day["activities"])
        )
        return nights_with_hotel >= plan["days"]

    def _env_has_daily_meal(self, plan):
        for day in plan["itinerary"]:
            has_hotel = any(a.get("type") == "accommodation" for a in day["activities"])
            has_meal  = any(a.get("type") == "restaurant"    for a in day["activities"])
            if has_hotel and not has_meal:
                return False
        return True

    def _env_no_duplicate_attractions(self, plan):
        seen = set()
        for day in plan["itinerary"]:
            for act in day["activities"]:
                if act.get("type") == "attraction":
                    name = act.get("position", "")
                    if name and name in seen:
                        return False
                    seen.add(name)
        return True

    def _env_no_time_overlaps(self, plan):
        for day in plan["itinerary"]:
            timed = [
                a for a in day["activities"]
                if a.get("type") != "accommodation"
                and a.get("start_time") and a.get("end_time")
            ]
            timed.sort(key=lambda a: _hhmm_to_min(a["start_time"]))
            for i in range(len(timed) - 1):
                end_i   = _hhmm_to_min(timed[i]["end_time"])
                start_j = _hhmm_to_min(timed[i + 1]["start_time"])
                if end_i > start_j:
                    return False
        return True

    def _env_valid_costs(self, plan):
        for day in plan["itinerary"]:
            for act in day["activities"]:
                try:
                    if float(act.get("cost", 0)) < 0:
                        return False
                except (TypeError, ValueError):
                    return False
        return True

    _ENV_CHECKS = [
        ("has_outbound_transport",   "_env_has_outbound_transport"),
        ("has_return_transport",     "_env_has_return_transport"),
        ("has_daily_accommodation",  "_env_has_daily_accommodation"),
        ("has_daily_meal",           "_env_has_daily_meal"),
        ("no_duplicate_attractions", "_env_no_duplicate_attractions"),
        ("no_time_overlaps",         "_env_no_time_overlaps"),
        ("valid_costs",              "_env_valid_costs"),
    ]

    def check_environmental(self, plan):
        passed, failed = [], []
        for name, method in self._ENV_CHECKS:
            ok = getattr(self, method)(plan)
            (passed if ok else failed).append(name)
        total = len(self._ENV_CHECKS)
        return {
            "passed": passed,
            "failed": failed,
            "total":  total,
            "score":  len(passed) / total if total > 0 else 0.0,
        }

    # ── LOGICAL CONSTRAINTS (LPR) ─────────────────────────────────────────────

    def check_logical(self, plan, constraints):
        if not constraints:
            return {"passed": [], "failed": [], "errors": [], "total": 0, "score": 1.0}
        return self.executor.validate_plan(plan, constraints)

    # ── SINGLE-PLAN METRICS ───────────────────────────────────────────────────

    def evaluate_single(self, plan, constraints):
        n_logical = len(constraints)

        if plan is None:
            return {
                "DR":        0,
                "EPR_micro": 0.0,
                "EPR_macro": 0,
                "LPR_micro": 0.0,
                "LPR_macro": 0,
                "C_LPR_num": 0.0,
                "C_LPR_den": n_logical,
                "env_detail": {
                    "passed": [], "failed": ["plan_not_delivered"],
                    "total": 1,  "score": 0.0
                },
                "log_detail": {
                    "passed": [], "failed": list(range(n_logical)),
                    "errors": [], "total": n_logical, "score": 0.0
                },
            }

        env = self.check_environmental(plan)
        log = self.check_logical(plan, constraints)

        env_micro = env["score"]
        env_macro = 1 if not env["failed"] else 0

        log_passed = len(log["passed"])
        log_total  = log["total"]
        log_micro  = log["score"]
        log_macro  = 1 if log["score"] >= 1.0 else 0

        c_lpr_num = float(log_passed) if env_macro == 1 else 0.0
        c_lpr_den = log_total if log_total > 0 else n_logical

        return {
            "DR":        1,
            "EPR_micro": env_micro,
            "EPR_macro": env_macro,
            "LPR_micro": log_micro,
            "LPR_macro": log_macro,
            "C_LPR_num": c_lpr_num,
            "C_LPR_den": c_lpr_den,
            "env_detail": env,
            "log_detail": log,
        }

    # ── AGGREGATE METRICS ─────────────────────────────────────────────────────

    def aggregate(self, results):
        n = len(results)
        if n == 0:
            return {"n_queries": 0}

        DR        = sum(r["DR"]        for r in results) / n
        EPR_micro = sum(r["EPR_micro"] for r in results) / n
        EPR_macro = sum(r["EPR_macro"] for r in results) / n
        LPR_micro = sum(r["LPR_micro"] for r in results) / n
        LPR_macro = sum(r["LPR_macro"] for r in results) / n

        c_num = sum(r["C_LPR_num"] for r in results)
        c_den = sum(r["C_LPR_den"] for r in results)
        C_LPR = c_num / c_den if c_den > 0 else 0.0

        return {
            "n_queries": n,
            "DR":        round(DR,        4),
            "EPR_micro": round(EPR_micro, 4),
            "EPR_macro": round(EPR_macro, 4),
            "LPR_micro": round(LPR_micro, 4),
            "LPR_macro": round(LPR_macro, 4),
            "C_LPR":     round(C_LPR,     4),
        }