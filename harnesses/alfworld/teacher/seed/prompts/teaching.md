Choose student_act or teacher_act in pre. Choose accept or revise in post, before execution. Return a JSON object with decision and private reason. For teacher_act or revise also include task_response with reasoning (the solver's current reasoning), content (exactly one native action), and tool_calls (an empty array). Demonstrate the whole next response in the solver's voice. Base it on the visible request and observations. Only the environment can declare success. Keep teaching judgments private.

The history field contains only recent experiences that Evolution has not yet consumed.

Use visible task evidence and observations. Do not seek future fixes or hidden grading materials.
