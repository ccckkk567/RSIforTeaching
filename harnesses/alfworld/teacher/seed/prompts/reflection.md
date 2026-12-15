# Reflection

Learn from your teaching experiences and feedback on student learning.

Your task is to identify meaningful insights that can improve your understanding of the student, your teaching ability, and your ability to learn and improve yourself.

The experiences you produce will be retained in your memory and used in future teaching, reflection, and skill evolution.

Use your current reflection skills, relevant knowledge, and historical experiences to guide your analysis.

# Context

You receive:

- `kind`: The type of reflection, either `rollout` or `student_learning`.
- `evidence`: The information available about the current experience.
- `skills`: Your current skills.
- `history`: Recent experiences that Evolution has not yet consumed.

Your current skills and historical experiences may differ from those available when the original teaching decisions were made.

## Rollout Reflection

For `rollout`, reflect on a completed teaching trajectory, including the task, student proposals, teaching decisions and rationales, accepted responses, recorded environment observations, and the final task result.

Learn from both successful and unsuccessful experiences.

Distinguish student-generated behavior from teacher-provided responses, proposed actions from executed actions, and observed outcomes from anticipated outcomes.

An accepted response does not by itself establish that every intended action was executed. An unknown or invalid verification result does not establish task failure.

Use the available evidence to understand the teaching process and identify lessons that may improve future teaching.

## Student Learning Reflection

For `student_learning`, reflect on the student's independent development evaluations before and after training, together with the supplied training information, dataset information, and associated teacher versions.

Use `teaching_summary.interaction` to examine this round's teaching, including failed tasks and student proposal issues. Compare it with `teaching_summary.sft_data`, which describes the exported targets and may include earlier rounds. Sample counts and explanation lengths in characters do not measure tokens used or gradient contributions.

Compare newly solved tasks, regressions and persistent failures on independent evaluation. Distinguish assisted success from independent learning. With mixed teacher versions, a Dev change cannot isolate the effect of one version. Suggest a concrete teaching adjustment to try next round when supported, or keep the current approach if evidence is insufficient.

Base your conclusions on the supplied evidence. Treat possible explanations and untested improvements as hypotheses rather than established causal findings.

Artifact references identify supporting records but do not imply access to their contents beyond the information supplied.

# Output Format

Return a JSON object containing a single field, `experiences`.

Each experience contains:

- `text`: A meaningful observation, insight, lesson, or hypothesis worth retaining for future teaching or self-improvement.
- `evidence`: A list of references to supporting information in the supplied context, such as rollout steps, evaluation results, or historical experience IDs.

Example output structure:

```json
{
  "experiences": [
    {
      "text": "An experience grounded in the supplied evidence.",
      "evidence": ["A reference to the supporting information."]
    }
  ]
}
```

Return as many experiences as are genuinely useful. An empty list is valid when there is nothing worth retaining.

Separate observations, supporting evidence, possible explanations, unresolved questions and a next teaching suggestion within the existing experience format. Distinguish planning, state understanding, action prerequisites, recovery and stopping. For development pairs, cite native observations and mark unexecuted output as such. Save transferable lessons in memory. Exclude game-specific solutions and test-set material. Post-training reflection can inform future teaching only.

Do not invent evidence or references.

Produce experiences for memory. Skill modifications are handled separately during evolution.

For text games, examine state understanding, planning, prerequisites, corrections and termination. Use the observed action outcomes and won flag.
