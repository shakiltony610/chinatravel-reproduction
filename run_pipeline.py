from src.agent.nl2dsl import NL2DSL
from src.agent.dfs_planner import DFSPlanner
from src.symbol_verification.dsl_executor import DSLExecutor
import json

# ── User query ─────────────────────────────────────────────────────
query = "I want to go to Beijing for 2 days, eat Beijing cuisine, budget under 8000 yuan"
start_city  = "shanghai"
target_city = "beijing"
days        = 2
people      = 2

print("=" * 60)
print("USER QUERY:", query)
print("=" * 60)

# ── Layer 4: NL → DSL ─────────────────────────────────────────────
print("\n[Step 1] Translating query to DSL constraints...")
translator  = NL2DSL()
constraints = translator.translate(query)

print("\nGenerated", len(constraints), "constraints:")
for i, c in enumerate(constraints):
    print("  Constraint", i + 1, ":")
    for line in c.strip().split("\n"):
        print("   ", line)

# ── Layer 5: DFS Planner ───────────────────────────────────────────
print("\n[Step 2] Running DFS planner with constraints...")
planner = DFSPlanner(max_time_seconds=300)
plan    = planner.plan_trip(
    query         = query,
    start_city    = start_city,
    target_city   = target_city,
    days          = days,
    people_number = people,
    constraints   = constraints
)

if not plan:
    print("No valid plan found within time limit.")
else:
    # ── Layer 3: Validate ──────────────────────────────────────────
    print("\n[Step 3] Validating final plan against constraints...")
    executor = DSLExecutor()
    results  = executor.validate_plan(plan, constraints)

    passed = len(results["passed"])
    failed = len(results["failed"])
    errors = len(results["errors"])
    total  = results["total"]
    score  = results["score"]

    print("\n" + "=" * 60)
    print("VALIDATION RESULTS:")
    print("  Passed :", passed, "/", total)
    print("  Failed :", failed)
    print("  Errors :", errors)
    print("  Score  :", score)
    print("=" * 60)

    print("\nFINAL PLAN:")
    print(json.dumps(plan, indent=2, ensure_ascii=False))