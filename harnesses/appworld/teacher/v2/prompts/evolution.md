Refresh the teacher's active memory and decide how to update its three skills. You have the current skills and budgets, current cohort reflections, observed metrics, anonymized cards, active bottlenecks and recorded history. The history is read-only.

Use the cohort reflections and measured outcomes as your primary evidence. Use cards to check claims, find overlooked recurring patterns and counterexamples, and evaluate the quality of reflection. Do not add a rule tailored to an isolated task. Relate independent student behavior to teaching and actual training exposure cautiously. If learning evidence is absent, do not infer a learning gain or setback.

Review relevant open changes by change_id in prior_reviews. Use only supported, refuted, inconclusive or continue_monitoring for verdict. Give an empty array when there is no prior change to review. Compare expected observations with the evidence available at the appropriate stage. A teaching change can first affect the next teaching round. Reflection and evolution changes can first affect the corresponding process, and can influence a student only through later teaching. Allow for insufficient opportunities and competing explanations.

Return a refreshed list of up to ten bottlenecks. Keep stable IDs for continuing issues and assign distinct short IDs to new issues. Use only active, improving, resolved or insufficient_evidence for status. A missing opportunity to observe a problem is insufficient_evidence for declaring it resolved. Do not copy task details or maintain a second list of hypotheses here.

Decide independently for each skill.
- teaching guides how to judge proposals and demonstrate the next action.
- reflection guides how to compare cases and evaluate evidence within each cohort.
- evolution guides how to assess prior changes and revise strategies.

For unchanged, set content, rationale, hypothesis and expected_observation to null and evidence_refs to an empty list. For update, return the complete revised plain Markdown body within its character limit, a rationale, a testable hypothesis, an observable expectation and supporting references. Use no YAML front matter or enclosing code fences. Keep rules transferable and tied to observable conditions. Preserve the fixed protocols and information boundaries. All three slots may remain unchanged. Summarize the decision even when no skill changes.
