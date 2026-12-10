import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock

from rsiforteaching.config import load_config
from rsiforteaching.data.records import Reply, Response
from rsiforteaching.interaction.controller import choose
from rsiforteaching.state import read, write
from rsiforteaching.workflows.experiment import advance_round

ROOT = Path(__file__).resolve().parents[1]


class PilotTest(unittest.IsolatedAsyncioTestCase):
    async def test_full_native_response_or_accepted_proposal(self):
        proposal = Reply(response=Response(reasoning="Inspect the room", content="look"))
        demo = Response(reasoning="Check what I am carrying", content="inventory")
        for source in ("teacher_act", "revise", "student"):
            student, teacher = AsyncMock(), AsyncMock()
            student.generate.return_value = proposal
            direct = {"decision": source, "task_response": demo.model_dump()}
            teacher.decide.side_effect = ([direct] if source == "teacher_act" else
                [{"decision": "student_act"}, direct if source == "revise" else {"decision": "accept"}])
            selected = await choose("ours", object(), student, teacher)
            self.assertEqual(selected.source, source)
            self.assertEqual(selected.accepted, proposal.response if source == "student" else demo)
            self.assertEqual(selected.tool_calls_source, "none")
            self.assertEqual(student.generate.await_count, int(source != "teacher_act"))

    def test_both_model_configs_and_final_stage(self):
        splits = []
        for size in ("0.8B", "4B"):
            config = load_config(ROOT / f"configs/experiments/swebench-pilot-v2-{size}.yaml",
                                 local=ROOT / f"configs/deployments/helios/pilot-v2-swebench-{size}.yaml")
            train, dev = (Path(config["benchmark"]["splits"][s]).read_text().splitlines() for s in ("train", "dev"))
            self.assertEqual((len(set(train)), len(set(dev)), len(set(train) & set(dev))), (64, 32, 0))
            self.assertEqual(config["name"], "pilot-v2-swegym-64-32-r1-ctx1")
            self.assertEqual(config["interaction"]["post_prompt"], "teaching.md")
            splits.append((train, dev))
            self.assertTrue(Path(config["inference"]["python"]).is_file())
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                write(root / "state.json", {"round": 1, "stage": "feedback"})
                advance_round(root, config, 1, previous_dev=1)
                self.assertEqual(read(root / "state.json")["stage"], "done")
        self.assertEqual(*splits)
