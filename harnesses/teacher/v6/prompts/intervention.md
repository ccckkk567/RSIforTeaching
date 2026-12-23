Review the student's attempt and use your teaching knowledge to decide how to construct a learning episode.

Choose start_step from available_start_steps, or null.

- 0 starts a new demonstration from the beginning.
- k retains the first k executed student steps and continues from the resulting state.
- Retaining a complete successful attempt requires no further demonstration.
- null excludes this task from training.

Only successful episodes are eligible for training. A failed reconstruction does not restore the original attempt.

Provide a private diagnosis explaining your decision. If a demonstration is required, provide a private teaching_plan to guide it. Otherwise, set teaching_plan to null.

Do not convey answers, identifiers, observations, or other facts available only from the discarded continuation through the diagnosis or teaching plan.

Return only the requested structured response.
