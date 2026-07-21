"""
ChinaTravel NeSy Reproduction - Evaluation Runner
==================================================
Usage:
    py eval_exp.py                  # run all 5 queries
    py eval_exp.py --queries 1      # run only first query
    py eval_exp.py --timeout 180    # shorter timeout per query
    py eval_exp.py --save-plans     # save plans to plans_output.json
"""

import argparse
import json
import time as time_module

from src.agent.nl2dsl         import NL2DSL
from src.agent.dfs_planner    import DFSPlanner
from src.evaluation.evaluator import ChinaTravelEvaluator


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
        "query":       "I want to visit Chengdu for 2 days with my partner, eat Sichuan cuisine, budget under 6000 yuan",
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
        "query":       "Trip to Guangzhou for 2 days, eat Cantonese cuisine, budget under 7000 yuan for 2 people",
        "start_city":  "beijing",
        "target_city": "guangzhou",
        "days":        2,
        "people":      2,
    },
]


def _sep(char="=", width=62):
    return char * width


def _print_query_result(result, elapsed):
    status = "FOUND" if result["DR"] else "NOT FOUND"
    print(f"  Status   : {status}  ({elapsed:.1f}s)")
    print(f"  DR       : {result['DR']}")
    print(f"  EPR-micro: {result['EPR_micro']:.3f}   EPR-macro: {result['EPR_macro']}")
    print(f"  LPR-micro: {result['LPR_micro']:.3f}   LPR-macro: {result['LPR_macro']}")
    print(f"  C-LPR    : {result['C_LPR_num']:.0f} / {result['C_LPR_den']} constraints qualify")
    if result["DR"]:
        if result["env_detail"]["failed"]:
            print(f"  ENV fail : {result['env_detail']['failed']}")
        if result["log_detail"]["failed"]:
            print(f"  LOG fail : {result['log_detail']['failed']}")


def _print_aggregate(agg):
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


def run_evaluation(queries, timeout=300, save_plans=False):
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

        constraints = translator.translate(q["query"])
        print(f"  [{q['id']}] {len(constraints)} constraints generated.")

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

        result             = evaluator.evaluate_single(plan, constraints)
        result["query_id"] = q["id"]
        result["elapsed"]  = round(elapsed, 1)
        all_results.append(result)

        print()
        _print_query_result(result, elapsed)

        if save_plans and plan:
            plans_out.append({"query_id": q["id"], "plan": plan})

    agg           = evaluator.aggregate(all_results)
    total_elapsed = time_module.time() - total_start
    print(f"\n  Total time: {total_elapsed:.1f}s")
    _print_aggregate(agg)

    if save_plans and plans_out:
        with open("plans_output.json", "w", encoding="utf-8") as f:
            json.dump(plans_out, f, indent=2, ensure_ascii=False)
        print("  Plans saved to plans_output.json")

    return all_results, agg


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout",    type=int,  default=300)
    parser.add_argument("--queries",    type=int,  default=None)
    parser.add_argument("--save-plans", action="store_true")
    args = parser.parse_args()

    queries = TEST_QUERIES[: args.queries] if args.queries else TEST_QUERIES
    run_evaluation(queries, timeout=args.timeout, save_plans=args.save_plans)