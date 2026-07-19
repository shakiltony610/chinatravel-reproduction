import traceback
from src.symbol_verification.concept_func import func_dict


# ── DSL EXECUTOR ──────────────────────────────────────────────────────────────
class DSLExecutor:
    """
    Executes DSL constraint code against a travel plan.

    This is the symbolic half of the NeSy system.
    The LLM generates DSL code as a string.
    This class runs that string using Python's exec() and eval().

    Example DSL code the LLM might generate:
        dining_cost = 0
        for act_i in allactivities(plan):
            if activity_type(act_i) == "restaurant":
                dining_cost = dining_cost + activity_cost(act_i)
        return dining_cost <= 1000

    This executor:
    1. Takes that string
    2. Injects func_dict so allactivities, activity_type etc are available
    3. Runs it against the plan
    4. Returns True (constraint satisfied) or False (constraint violated)
    """

    def __init__(self):
        # Build the execution namespace
        # This is the "environment" the DSL code runs inside
        # It contains all 35 concept functions by name
        self.namespace = dict(func_dict)

    def execute(self, dsl_code, plan):
        """
        Run DSL constraint code against a plan.

        Args:
            dsl_code : string of Python DSL code
                       Must end with a return statement
            plan     : the travel plan dict to validate

        Returns:
            True  — constraint is satisfied
            False — constraint is violated
            None  — code had a syntax or runtime error
        """
        # Add plan to the namespace so DSL code can access it
        local_env = {**self.namespace, "plan": plan}

        # DSL code uses "return" statements but exec() doesn't support return
        # at top level. We wrap it in a function to make it work.
        # Original DSL:
        #     dining_cost = 0
        #     for act_i in allactivities(plan):
        #         ...
        #     return dining_cost <= 1000
        #
        # Wrapped version:
        #     def _dsl_func(plan):
        #         dining_cost = 0
        #         for act_i in allactivities(plan):
        #             ...
        #         return dining_cost <= 1000

        # Indent each line of DSL code by 4 spaces
        indented = "\n".join("    " + line for line in dsl_code.splitlines())

        # Build the wrapped function
        wrapped = f"def _dsl_func(plan):\n{indented}"

        try:
            # Step 1: compile and run the function definition
            exec(wrapped, local_env)

            # Step 2: call the function with the plan
            result = local_env["_dsl_func"](plan)

            # Step 3: return the boolean result
            return bool(result)

        except SyntaxError as e:
            print(f"[DSLExecutor] Syntax error in DSL code:")
            print(f"  {e}")
            print(f"DSL code was:\n{dsl_code}")
            return None

        except Exception as e:
            print(f"[DSLExecutor] Runtime error:")
            print(f"  {e}")
            print(f"DSL code was:\n{dsl_code}")
            return None

    def validate_plan(self, plan, constraints):
        """
        Validate a plan against a list of DSL constraint strings.

        Args:
            plan        : the travel plan dict
            constraints : list of DSL code strings

        Returns:
            dict with:
            - passed  : list of constraints that passed
            - failed  : list of constraints that failed
            - errors  : list of constraints that had errors
            - score   : fraction of constraints passed (0.0 to 1.0)
        """
        passed = []
        failed = []
        errors = []

        for i, constraint in enumerate(constraints):
            result = self.execute(constraint, plan)

            if result is True:
                passed.append(i)
            elif result is False:
                failed.append(i)
            else:
                errors.append(i)

        total = len(constraints)
        score = len(passed) / total if total > 0 else 0.0

        return {
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "score":  round(score, 3),
            "total":  total
        }