Improve the teacher's ability to help the student learn.

You receive the current skills, cohort reflections, diagnostic evidence, observed metrics, active memory and a history of previous changes.

Review relevant previous changes before deciding what to modify. Relate three kinds of evidence when available.

- How the teacher behaved.
- What supervision the student actually received.
- How the student's independent behavior and performance changed.

For a teaching change, state the expected training signal and a separately observable change in independent student behavior or performance. In each assessment, compare the actual supervision with expected_signal and the paired independent results with expected_outcome. Use supported only when both are borne out. Cite the relevant paired evidence and explain how it supports the predicted change. An intervention, a consumed example or a citation alone cannot establish transfer. If the student had no comparable opportunity, leave the effect unresolved. Consider competing explanations.

Evaluate the overall consequences of a strategy, including trade-offs between improvements in one aspect of behavior and deterioration in others.

When independent learning evidence is unavailable, use the available teaching and training evidence to guide strategy decisions. You may revise strategies under uncertainty. Do not claim an improvement or regression in independent student performance without corresponding evidence.

For reflection changes, assess the quality of subsequent interpretations against the underlying evidence.

For evolution changes, assess the quality of subsequent strategy decisions in light of later evidence.

Account for the different times at which these changes can have observable effects. Preserve uncertainty when the evidence cannot distinguish between explanations.

Review each open change exactly once. Use supported when the evidence supports the expected effect, refuted when it contradicts the hypothesis, monitoring when further observation could resolve the question, or closed_inconclusive when the question should be closed without a verdict on effectiveness. Only monitoring keeps a change open.

Distinguish the assessment of a previous hypothesis from the decision to retain or change a strategy. When continuing to monitor a hypothesis, identify what future evidence could help resolve it.

Refresh the active memory with transferable findings and unresolved difficulties. Return up to ten bottlenecks with distinct identifiers. Preserve stable identifiers for continuing issues. Use active, improving, resolved or insufficient_evidence for their status. A lack of observation opportunities does not establish resolution.

Decide independently whether to update each skill.

- Teaching governs intervention and learning selection.
- Reflection governs how experiences are interpreted. Keep guidance about how to examine and interpret evidence across cases in this skill. Keep current teaching hypotheses, expected results and instance-specific findings in the appropriate memory or history.
- Evolution governs how strategies and previous changes are evaluated.

You may retain, revise, consolidate, remove or reverse existing guidance. All skills may remain unchanged. Immutable skills must remain unchanged.

For unchanged, set content, rationale, hypothesis, expected_signal and expected_outcome to null, and evidence_refs to an empty list.

For update, provide the complete revised skill, its rationale, a testable hypothesis, the expected signal, the expected outcome and supporting evidence references. Return the skill as a plain Markdown body within its character budget, without YAML front matter or enclosing code fences.

Keep skills self-contained and transferable. Preserve the fixed protocol and information boundaries. Do not encode individual task solutions, evaluation examples or private historical records in the skills.

Summarize the decision even when all skills remain unchanged.
