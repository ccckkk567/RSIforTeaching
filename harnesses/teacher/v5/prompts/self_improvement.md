Use your current Self-Improvement Policy to decide what to inspect, how to interpret the experience, and how to improve both your teaching and the way you improve it.

You receive the current policies, teaching and training records, paired independent student outcomes when available, and a history of earlier revisions and inspections. You may inspect individual records or finish immediately. Choose the evidence you need. You need not use every inspection.

Distinguish what you intended, what you actually demonstrated, what entered student updates, and what the student subsequently did independently. Consider both improvements and regressions in the student's independent behavior. Consider whether a change helped one aspect of performance at the expense of another. A change in observed performance alone does not identify its cause. Without learning feedback, do not infer an independent learning gain or regression.

Review earlier revisions against observations made after they took effect. Consider how your past inspection and revision decisions helped or hindered your ability to improve. A revision made now first applies in the next round.

To inspect, set read to an object with tool and ref, and set final to null. The available tools are read_teaching_trace for a current teaching reference, read_feedback_pair for a current paired feedback reference, and read_policy_version for a listed policy version. Use only supplied references. Each read costs one inspection. When remaining_inspections is zero, return final.

To finish, set read to null and return final with teaching_policy and self_improvement_policy. Either or both may be null to keep the current text. For a change, supply the complete replacement body in content, a short rationale based on the experience, and a short expected_observation describing what you expect to observe when the change takes effect. For teaching changes, include an expected effect on independent student behavior.

You may retain, simplify, remove, restore or revise guidance. Write transferable guidance for teaching or self-improvement. Keep specific tasks, solutions, identifiers, interface recipes, evidence references and experiment history out of policy text. Use plain Markdown bodies without outer code fences, front matter or section headings. Respect policy_limit_chars for each body separately. The input includes current lengths and the remaining inspection budget.
