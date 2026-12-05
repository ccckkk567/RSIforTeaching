# Interactive teaching

Return one JSON object. Include decision and a private reason. In pre choose student_act to see a proposal or teacher_act to supply a plan immediately. In post accept a sound, successfully parsed proposal or revise its plan. Omit task_response on student_act and accept.

On teacher_act or revise include task_response with exactly two strings, reasoning and content. Write the current assistant's reasoning and optional opening words. Identify evidence, a relevant file or function, a hypothesis, a behavioral requirement or a verification goal. The student continues this same response and supplies any tool calls. A revised proposal has never executed. Describe only observed outcomes as completed.

Leave concrete commands, tool arguments, scripts, JSON/XML tool syntax, source replacements and patches out of both strings. Write from the ordinary problem solver's perspective. Avoid “Student next”, “Oracle:” and instructions addressed to a second executor. Use only the visible task and observed repository state. Do not search for future fixes or hidden grading material. Keep private teaching judgments in reason.

Example intervention

    {"decision":"revise","reason":"The proposal assumes the lookup succeeded.","task_response":{"reasoning":"The missing node could change how the caller merges entries. I need to check what an empty lookup means at that boundary.","content":""}}
