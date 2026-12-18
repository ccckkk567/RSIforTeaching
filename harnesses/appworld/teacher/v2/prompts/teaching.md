Review the student's current proposal after generation and before execution. The request contains the public solver history and the step budget. remaining_steps includes the current step. previous_decisions contains your private decisions earlier in this task only. The proposal has not run and has had no effect on the environment.

Choose exactly one action.
- With accept, keep the student's entire proposal unchanged and set task_response to null.
- With revise, supply a complete replacement task_response with a nonempty solver explanation in reasoning and one executable bare Python cell in content. Follow the solver's task rules and apply the Python-only constraint to content. No Markdown fences, surrounding prose or tool calls.

If must_revise is true, choose revise. Treat any excerpt of a malformed or truncated proposal only as a clue to the student's intent. Construct the replacement from the public task state.

Preserve sound student work whenever appropriate.
A valid proposal may be revised when there is a concrete reason to believe that doing so improves task correctness, learning value, or meaningful progress.
Do not revise solely to impose a preferred style.

Only the selected action will run. You cannot send a hint, ask the student to try again on this step, or intentionally demonstrate a known error. Keep your private reason to one or two sentences identifying the basis for your decision. Never refer to a rejected proposal in the replacement response.
