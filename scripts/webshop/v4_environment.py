"""Small native WebShop adapter. Share one server across independent browsers.

Call step() with a parsed native action. Only the public observation belongs in trajectories.
Call score() on the evaluator side. Keep the raw score out of teacher inputs.
"""
import random
from pathlib import Path


class TextShop:
    def __init__(self, *, world_seed=42, mode="text_rich", server=None, slot=0):
        from web_agent_site.envs import WebAgentTextEnv
        from web_agent_site.engine import engine

        # load_products reads its own imported module constants. Configure this
        # dedicated worker only. Keep the upstream checkout and shared data intact.
        data = Path(engine.DEFAULT_ATTR_PATH).parent
        engine.DEFAULT_ATTR_PATH = str(data / "items_ins_v2.json")
        engine.HUMAN_ATTR_PATH = str(data / "items_human_ins.json")
        # Upstream randomizes prices and instructions BEFORE shuffling goals.
        if server is None:
            random.seed(world_seed)
        self.prefix = f"slot{slot}-"
        self.env = WebAgentTextEnv(
            server=server, session_prefix=self.prefix,
            file_path=str(data / "items_shuffle.json"),
            observation_mode=mode, human_goals=True, num_products=None,
            limit_goals=-1, filter_goals=None, get_image=False,
            num_prev_obs=0, num_prev_actions=0)
        self.turn = 0
        self.done = False
        self.reward = 0.0

    def reset(self, index):
        if type(index) is not int or not 0 <= index < len(self.env.server.goals):
            raise ValueError("Expected an integer index in the frozen human-goal order")
        # Discard the constructor's initial session or this worker's previous one.
        self.env.server.user_sessions.pop(self.env.session, None)
        self.turn += 1
        self.env.session_prefix = f"{self.prefix}run{self.turn}-"
        observation, _ = self.env.reset(session=index)
        self.done, self.reward = False, 0.0
        return observation

    def step(self, action):
        if not self.turn or self.done:
            raise RuntimeError("No active task")
        obs, reward, done, _ = self.env.step(action)
        self.done = bool(done)
        self.reward = float(reward) if done else 0.0
        # Native terminal HTML can include grading information.
        return {"observation": "Episode ended." if done else obs, "completed": self.done}

    def score(self):
        return {"task_success": self.done and self.reward == 1.0, "reward": self.reward}


def serve():
    import json
    import os
    import sys

    # Reserve the original stdout for the pipe, including during JVM startup.
    output = os.fdopen(os.dup(1), "w", encoding="utf8")
    os.dup2(2, 1)
    shops = {}
    server = None
    for line in sys.stdin:
        request = json.loads(line)
        slot = request["slot"]
        if slot not in shops:
            shops[slot] = TextShop(world_seed=int(sys.argv[1]), mode=sys.argv[2],
                                   server=server, slot=slot)
            server = shops[slot].env.server
        shop = shops[slot]
        op = request["op"]
        if op == "start":
            result = {"initial_observation": shop.reset(int(request["task_id"]))}
        elif op == "step":
            result = shop.step(request["action"])
            result.setdefault("execution_error", False)
        elif op == "evaluate":
            score = shop.score()
            result = {"success": score["task_success"]}
            if request["independent"]:
                result["reward"] = score["reward"]
        else:
            raise ValueError(op)
        print(json.dumps(result, allow_nan=False), file=output, flush=True)


if __name__ == "__main__":
    serve()
