"""Only the V4 changes to the existing structured-output contract."""
from .v2_formats import (
    FORMATS as PREVIOUS, I, S, SS, arr, bottleneck, enum, explanation, nullable, obj, strict,
)

action = dict(S, description="One complete native environment action.")
slot = obj(operation=enum("unchanged", "update"), content=nullable(S),
           rationale=nullable(S), hypothesis=nullable(S), expected_signal=nullable(S),
           expected_outcome=nullable(S), evidence_refs=SS)
review = obj(change_id=S, verdict=enum("supported", "refuted", "monitoring", "closed_inconclusive"),
             evidence_refs=SS, assessment=S, takeaway=S)

FORMATS = {
    **PREVIOUS,
    "expert_action": strict("expert_action", obj(explanation=explanation, content=action)),
    "teaching_post": strict("teaching_post", obj(
        decision=enum("accept", "revise"), reason=S,
        task_response=nullable(obj(reasoning=explanation, content=action)))),
    "learning_selection": strict("learning_selection", obj(target_steps=arr(I), rationale=S)),
    "unified_evolution": strict("unified_evolution", obj(
        prior_reviews=arr(review), refreshed_bottlenecks=arr(bottleneck),
        skills_update=obj(teaching=slot, reflection=slot, evolution=slot), change_summary=S)),
}
