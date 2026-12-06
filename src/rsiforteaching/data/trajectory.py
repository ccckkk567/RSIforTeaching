from rsiforteaching.state import append, rows


class Trajectory:
    def __init__(self, directory):
        self.directory = directory

    def decision(self, index, request, selected):
        append(self.directory / "trajectory.jsonl", {"event": "decision", "step_index": index,
               "request": request.model_dump(), **selected.model_dump(exclude={"private", "proposal"})})
        append(self.directory / "teaching_log.jsonl", {"step_index": index, **selected.private,
               "proposal": selected.proposal.model_dump() if selected.proposal else None})

    def observation(self, index, call_id, result):
        append(self.directory / "trajectory.jsonl", {"event": "observation", "step_index": index,
               **({"tool_call_id": call_id} if call_id is not None else {}), "result": result})


def steps(directory):
    for event in rows(directory / "trajectory.jsonl"):
        if event["event"] == "decision":
            yield event
