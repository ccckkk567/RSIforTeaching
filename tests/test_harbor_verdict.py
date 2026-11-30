import unittest

from rsiforteaching.evaluation.metrics import verdict


class HarborVerdictTest(unittest.TestCase):
    def test_reward_valid_controls_task_verdict(self):
        benchmark = {"reward_key": "reward", "valid_rewards": [0, 1], "success_value": 1}
        cases = [
            ("normal_pass", True, None, {"reward": 1}, (True, "passed")),
            ("timeout_pass", True, "AgentTimeoutError", {"reward": 1}, (True, "passed")),
            ("timeout_fail", True, "AgentTimeoutError", {"reward": 0}, (False, "failed")),
            ("invalid_api", False, "ApiError", {"reward": 1}, (None, "infrastructure_error")),
            ("invalid_verifier", False, "VerifierOutputParseError", {"reward": 1}, (None, "verifier_error")),
            ("invalid_without_exception", False, None, {"reward": 1}, (None, "unknown_verifier_result")),
            ("unsupported_reward", True, None, {"reward": 0.5}, (None, "unknown_verifier_result")),
            ("missing_reward_key", True, "AgentTimeoutError", {}, (None, "unknown_verifier_result")),
            ("missing_validity", None, None, {"reward": 1}, (None, "unknown_verifier_result")),
        ]
        for label, valid, error, rewards, expected in cases:
            with self.subTest(case=label):
                result = {
                    "verifier_result": {"rewards": rewards},
                    "exception_info": {"exception_type": error} if error else None,
                }
                if valid is not None:
                    result["reward_valid"] = valid
                self.assertEqual(verdict(result, benchmark), expected)
