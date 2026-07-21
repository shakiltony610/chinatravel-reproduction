"""
ChinaTravel NeSy Reproduction — Evaluation Runner
==================================================
Runs the full pipeline (NL2DSL → DFSPlanner → Evaluator) on a set of test
queries and reports DR, EPR, LPR, and C-LPR metrics.

Usage
-----
    py evaluate.py                  # run the default 5-query test set
    py evaluate.py --timeout 180    # shorter per-query timeout (seconds)
    py evaluate.py --queries 3      # run only the first N queries
"""

import argparse
import json
import time as time_module

from src.agent.nl2dsl       import NL2DSL
from src.agent.dfs_planner  import DFSPlanner
from src.evaluation.evaluator import ChinaTravelEvaluator


# ── TEST QUERY SET ────────────────────────────────────────────────────────────
# Covers: different cities, day counts, cuisine types, budgets, group sizes.
# Each query is independent — the same planner instance is reused across queries
# (tool caches avoid redundant CSV loads).

TEST_QUERIES = [
    {
        "id": 1,
        "query":       "I want to go to Beijing for 2 days, eat Beijing cuisine, budget under 8000 yuan",
        "start_city":  "shanghai",
        "target_city": "beijing",
        "days":        2,
        "people":      2,
    },
    {
        "id": 2,
        "query":       "Plan a 3-day trip to Shanghai for 2 people, budget under 12000 yuan",
        "start_city":  "beijing",
        "target_city": "shanghai",
        "days":        3,
        "people":      2,
    },
    {
        "id": 3,
        "query":       "I want to visit Chengdu for 2 days with my partner, eat Sichuan cuisine, budget under 9000 yuan",
        "start_city":  "shanghai",
        "target_city": "chengdu",
        "days":        2,
        "people":      2,
    },
    {
        "id": 4,
        "query":       "2-day trip to Hangzhou for 2 people, budget under 5000 yuan",
        "start_city":  "shanghai",
        "target_city": "hangzhou",
        "days":        2,
        "people":      2,
    },
    {
        "id": 5,
        "query":       "Trip to Guangzhou for 2 days, eat Cantonese cuisine, budget under 10000 yuan for 2 people",
        "start_city":  "beijing",
        "target_city": "guangzhou",
        "days":        2,
        "people":      2,
    },
]


# ── FORMATTING HELPERS ────────────────────────────────────────────────────────

def _sep(char="=", width=62):
    return char * width

def _print_query_result(q, result, elapsed):
    """Print per-query metrics in a readable table."""
    status = "FOUND" if result["DR"] else "NOT FOUND"
    print(f"\n  Status   : {status}  ({elapsed:.1f}s)")
    print(f"  DR       : {result['DR']}")
    print(f"  EPR-micro: {result['EPR_micro']:.3f}   EPR-macro: {result['EPR_macro']}")
    print(f"  LPR-micro: {result['LPR_micro']:.3f}   LPR-macro: {result['LPR_macro']}")
    print(f"  C-LPR    : {result['C_LPR_num']:.0f} / {result['C_LPR_den']} constraints qualify")

    if result["DR"]:
        env_fail = result["env_detail"]["failed"]
        log_fail = result["log_detail"]["failed"]
        if env_fail:
            print(f"  ENV fail : {env_fail}")
        if log_fail:
            print(f"  LOG fail : {log_fail}")

def _print_aggregate(agg):
    """Print final aggregated metrics table."""
    print()
    print(_sep())
    print("  FINAL EVALUATION RESULTS")
    print(_sep())
    print(f"  Queries evaluated : {agg['n_queries']}")
    print()
    print(f"  {'Metric':<20}  {'Value':>8}")
    print(f"  {'-'*20}  {'-'*8}")
    print(f"  {'DR':<20}  {agg['DR']:>8.4f}")
    print(f"  {'EPR-micro':<20}  {agg['EPR_micro']:>8.4f}")
    print(f"  {'EPR-macro':<20}  {agg['EPR_macro']:>8.4f}")
    print(f"  {'LPR-micro':<20}  {agg['LPR_micro']:>8.4f}")
    print(f"  {'LPR-macro':<20}  {agg['LPR_macro']:>8.4f}")
    print(f"  {'C-LPR':<20}  {agg['C_LPR']:>8.4f}")
    print(_sep())


# ── MAIN RUNNER ───────────────────────────────────────────────────────────────

def run_evaluation(queries, timeout=300, save_plans=False):
    """
    Run the full pipeline on each query and compute metrics.

    Parameters
    ----------
    queries    : list of query dicts (see TEST_QUERIES above)
    timeout    : per-query DFS time limit in seconds
    save_plans : if True, write final plans to plans_output.json

    Returns
    -------
    (all_results, aggregated_metrics)
    """
    translator = NL2DSL()
    planner    = DFSPlanner(max_time_seconds=timeout)
    evaluator  = ChinaTravelEvaluator()

    all_results = []
    plans_out   = []
    total_start = time_module.time()

    for q in queries:
        print()
        print(_sep())
        print(f"  Query {q['id']}: {q['query']}")
        print(_sep())

        # ── Step 1: NL → DSL ──────────────────────────────────────────────
        print("\n[Step 1] NL2DSL ...")
        constraints = translator.translate(q["query"])
        print(f"  Generated {len(constraints)} constraints.")

        # ── Step 2: DFS Planning ──────────────────────────────────────────
        print("\n[Step 2] DFS Planner ...")
        t0 = time_module.time()
        plan = planner.plan_trip(
            query         = q["query"],
            start_city    = q["start_city"],
            target_city   = q["target_city"],
            days          = q["days"],
            people_number = q["people"],
            constraints   = constraints,
        )
        elapsed = time_module.time() - t0

        # ── Step 3: Evaluate ──────────────────────────────────────────────
        print("\n[Step 3] Evaluating ...")
        result              = evaluator.evaluate_single(plan, constraints)
        result["query_id"]  = q["id"]
        result["query"]     = q["query"]
        result["elapsed_s"] = round(elapsed, 1)
        all_results.append(result)

        _print_query_result(q, result, elapsed)

        if save_plans and plan:
            plans_out.append({"query_id": q["id"], "query": q["query"], "plan": plan})

    # ── Aggregate ─────────────────────────────────────────────────────────
    agg = evaluator.aggregate(all_results)
    total_elapsed = time_module.time() - total_start
    print(f"\n  Total evaluation time: {total_elapsed:.1f}s")
    _print_aggregate(agg)

    # ── Save plans ────────────────────────────────────────────────────────
    if save_plans and plans_out:
        with open("plans_output.json", "w", encoding="utf-8") as f:
            json.dump(plans_out, f, indent=2, ensure_ascii=False)
        print("\n  Plans saved to plans_output.json")

    return all_results, agg


# ── ENTRY POINT ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ChinaTravel evaluation runner")
    parser.add_argument("--timeout", type=int,  default=300,
                        help="Per-query DFS timeout in seconds (default: 300)")
    parser.add_argument("--queries", type=int,  default=None,
                        help="Run only the first N queries (default: all)")
    parser.add_argument("--save-plans", action="store_true",
                        help="Write completed plans to plans_output.json")
    args = parser.parse_args()

    queries = TEST_QUERIES
    if args.queries:
        queries = queries[: args.queries]

    run_evaluation(queries, timeout=args.timeout, save_plans=args.save_plans)