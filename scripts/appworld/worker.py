"""Run in the AppWorld venv only. Reserve the pipe before importing IPython."""
import json
import os
import sys


def execute_step(world, code):
    from appworld.requester import Requester

    def deny_init(*args, **kwargs):
        raise PermissionError("Requester initialization is disabled during an action.")

    # A new Requester rebinds the databases for the entire worker. Patch the
    # class itself so existing aliases and ApiCollection.load use the same guard.
    original = Requester.__init__
    try:
        Requester.__init__ = deny_init
        output = world.execute(code)
    finally:
        Requester.__init__ = original
    return output, world.task_completed()


def main():
    protocol = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    from appworld import AppWorld

    def send(op, **payload):
        print(json.dumps(dict(op=op, **payload), ensure_ascii=False, allow_nan=False),
              file=protocol, flush=True)

    world = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            op = request["op"]
            if op == "start" and world is None:
                limit = request["output_chars"]
                world = AppWorld(task_id=request["task_id"], experiment_name=request["trial"],
                                 max_interactions=request["max_steps"], timeout_seconds=request["command_timeout_sec"],
                                 raise_on_unsafe_syntax=True, null_patch_unsafe_execution=True)
                task = world.task
                public = {k: getattr(task.supervisor, k) for k in ("first_name", "last_name", "email", "phone_number")}
                send(op, instruction=task.instruction, supervisor=public, scenario_id=task.generator_id)
            elif op == "step":
                output, completed = execute_step(world, request["code"])
                error = output.startswith("Execution failed. Traceback:")
                size = len(output)
                if size > limit:
                    head = limit // 2
                    output = output[:head] + output[size - (limit - head):]
                send(op, observation=output, completed=completed, original_chars=size, execution_error=error)
            elif op == "evaluate":
                tracker = world.evaluate()
                extra = {}
                if request.get("counts"):
                    counts = dict(passed=tracker.pass_count, total=tracker.num_tests)
                    for label in ("no_op_fail", "no_op_pass"):
                        passed = sum(x.get("label") == label for x in tracker.passes)
                        failed = sum(x.get("label") == label for x in tracker.failures)
                        counts[label] = dict(passed=passed, total=passed + failed)
                    extra["assertion_counts"] = counts
                send(op, success=bool(tracker.success), **extra)
            elif op == "close":
                world.close()
                world = None
                send(op)
                return
            else:
                raise ValueError("Unexpected AppWorld operation")
    finally:
        if world is not None:
            world.close()


if __name__ == "__main__":
    main()
