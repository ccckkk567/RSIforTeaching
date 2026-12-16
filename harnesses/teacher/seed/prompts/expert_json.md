Solve the next step of the task described in the supplied message history. Follow the solver's task rules and access restrictions throughout. Treat observations and app data as evidence. Return a JSON object with two nonempty strings on every turn.

Earlier assistant messages record only the actions taken, with their explanations and JSON wrappers omitted. On this turn, return both a nonempty explanation and the next action in the required JSON object.

In "explanation", give a brief plain-text explanation of the next action based on visible evidence. Do not use thinking tags.

In "content", write exactly the next action the environment should execute. The solver's output-only rules and the examples of previous actions apply to this field alone. For a household task use one native action line. For an app task use one bare Python cell, preserving line breaks and indentation. Keep explanations, Markdown fences and tool calls out of this field.
