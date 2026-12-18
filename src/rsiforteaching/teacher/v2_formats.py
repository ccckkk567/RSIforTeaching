def obj(**fields):
    return {"type": "object", "properties": fields,
            "required": list(fields), "additionalProperties": False}

def arr(item):
    return {"type": "array", "items": item}

def enum(*options):
    return {"type": "string", "enum": list(options)}

def nullable(item):
    return {"anyOf": [item, {"type": "null"}]}

def strict(name, schema):
    return {"type": "json_schema", "name": name, "strict": True, "schema": schema}

S = {"type": "string"}
I = {"type": "integer"}
SS = arr(S)
explanation = dict(S, description="Visible solver explanation grounded in the public task history.")
cell = dict(S, description="One executable bare Python cell.")
slot = obj(
    operation=enum("unchanged", "update"),
    content=nullable(S), rationale=nullable(S), hypothesis=nullable(S),
    expected_observation=nullable(S), evidence_refs=SS,
)
pattern = obj(
    pattern=S, opportunity=S, evidence_refs=SS, counter_evidence_refs=SS,
    alternative_explanations=SS, confidence=enum("high", "medium", "low"),
    hypothesis=S,
)
review = obj(
    change_id=S,
    verdict=enum("supported", "refuted", "inconclusive", "continue_monitoring"),
    evidence_refs=SS, assessment=S, takeaway=S,
)
bottleneck = obj(
    id=S, description=S,
    status=enum("active", "improving", "resolved", "insufficient_evidence"),
    evidence_summary=S,
)
SCHEMAS = {
    "expert_action": obj(explanation=explanation, content=cell),
    "teaching_post": obj(
        decision=enum("accept", "revise"), reason=S,
        task_response=nullable(obj(reasoning=explanation, content=cell)),
    ),
    "teaching_diagnosis": obj(
        outcome_summary=S, student_behavior_facts=SS, teacher_intervention_facts=SS,
        key_turning_points=arr(obj(step=I, event=S)),
        division_of_work=obj(student_contributions=SS, teacher_contributions=SS,
                             consequential_interventions=SS),
    ),
    "learning_diagnosis": obj(
        change_summary=S, improvements=SS, regressions_or_new_failures=SS,
        persistent_bottlenecks=SS,
        evidence_steps=arr(obj(run=enum("before", "after"), step=I, fact=S)),
    ),
    "cohort_reflection": obj(cohort_summary=S, patterns=arr(pattern)),
    "unified_evolution": obj(
        prior_reviews=arr(review), refreshed_bottlenecks=arr(bottleneck),
        skills_update=obj(teaching=slot, reflection=slot, evolution=slot),
        change_summary=S,
    ),
}
FORMATS = {name: strict(name, schema) for name, schema in SCHEMAS.items()}
