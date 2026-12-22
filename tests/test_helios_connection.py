import asyncio
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import AsyncMock, Mock, patch

import httpx

from rsiforteaching.attempts import current_attempt
from rsiforteaching.config import load_config
from rsiforteaching.data.records import Request
from rsiforteaching.integrations.inference import Student, student_connection
from rsiforteaching.integrations.service import StudentService
from rsiforteaching.workflows.experiment import open_run


class HeliosConnectionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.attempt = self.root / "logs/attempts/test"
        self.attempt.mkdir(parents=True)
        self.addCleanup(current_attempt.reset, current_attempt.set(self.attempt))
        entry = Path(__file__).resolve().parents[1] / "configs/experiments/swebench-0.8B.yaml"
        self.config = load_config(entry, method="base")
        self.student = self.config["student"]
        self.student.update(model_path=str(self.root), api_url_env="TEST_RSI_URL", api_key_env="TEST_RSI_KEY")
        self.config["inference"].update(bind_host="0.0.0.0", readiness="log-and-http", python="wrapper", tp=1)
        self.url, self.key = "http://gpu.example:9017/v1", "fake-attempt-token"
        self.enterContext(patch.dict(os.environ, TEST_RSI_URL=self.url, TEST_RSI_KEY=self.key))

    def process(self):
        stream = asyncio.StreamReader()
        stream.feed_data(f"server_args={{'api_key': '{self.key}'}}\n".encode())
        stream.feed_data(b"The server is fired up and ready to roll!\n")
        stream.feed_eof()
        return Mock(stdout=stream, pid=42, wait=AsyncMock(return_value=0), returncode=None)

    def test_environment_errors_and_resume(self):
        self.config["output_root"] = str(self.root)
        path = open_run(self.config, resume=False)
        self.assertEqual(student_connection(self.student), (self.url, self.key))
        with patch.dict(os.environ, TEST_RSI_URL="http://next.example:9018/v1", TEST_RSI_KEY="new-key"):
            self.assertEqual(student_connection(self.student), (os.environ["TEST_RSI_URL"], "new-key"))
            self.assertEqual(open_run(self.config, resume=True), path)
        for value in ("", "ftp://host:9017/v1", "http://host/v1", "http://0.0.0.0:9017/v1",
                      f"http://user:{self.key}@gpu:123/v1", f"http://gpu:123/v1?key={self.key}"):
            with self.subTest(value=value), patch.dict(os.environ, TEST_RSI_URL=value):
                with self.assertRaises(ValueError) as failure:
                    Student(self.student)
                self.assertNotIn(self.key, str(failure.exception))
        with patch.dict(os.environ, TEST_RSI_KEY=""):
            with self.assertRaises(ValueError):
                student_connection(self.student)

    async def test_service_and_student(self):
        request = Request(messages=[{"role": "user", "content": "hello"}], tools=[], generation={"temperature": 0.4})
        client = httpx.AsyncClient
        for dynamic in (True, False):
            student = self.student.copy()
            settings = self.config["inference"].copy()
            base = self.url if dynamic else student["api_url"]
            if not dynamic:
                del student["api_url_env"], student["api_key_env"], settings["readiness"], settings["bind_host"]
            def respond(req):
                self.assertEqual(req.headers.get("Authorization"), f"Bearer {self.key}" if dynamic else None)
                if req.method == "GET":
                    self.assertTrue(dynamic)
                    self.assertEqual(str(req.url), base + "/models")
                    return httpx.Response(200, json={"data": [{"id": student["served_name"]}]})
                self.assertEqual(str(req.url), base + "/chat/completions")
                self.assertEqual(json.loads(req.content), request.wire())
                return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]})

            def build_client(**options):
                self.assertEqual(options["trust_env"], not dynamic)
                return client(transport=httpx.MockTransport(respond), **options)

            proc = self.process()
            service = StudentService(self.root, {**self.config, "student": student, "inference": settings})
            with self.subTest(dynamic=dynamic), patch("asyncio.create_subprocess_exec", return_value=proc) as launch, \
                 patch("os.killpg", create=True), patch("httpx.AsyncClient", side_effect=build_client):
                await service.activate("checkpoint")
                args = launch.call_args.args
                self.assertEqual(args[args.index("--host") + 1], "0.0.0.0" if dynamic else "127.0.0.1")
                self.assertEqual(args[args.index("--port") + 1], "9017" if dynamic else "8000")
                self.assertEqual("--api-key" in args, dynamic)
                if dynamic:
                    self.assertEqual(args[args.index("--api-key") + 1], self.key)
                    log = (self.attempt / "inference.log").read_bytes()
                    self.assertNotIn(self.key.encode(), log)
                    self.assertIn(b"[REDACTED]", log)
                self.assertEqual((await Student(student).generate(request)).response.content, "hi")
                await service.stop()
                proc.wait.assert_awaited_once()

    async def test_readiness_failure_stops_owned_process(self):
        client = httpx.AsyncClient
        for status in (401, 200, "timeout"):
            async def respond(req):
                if status == "timeout":
                    await asyncio.Event().wait()
                return httpx.Response(status, json={"data": [{"id": "other"}]})

            proc = self.process()
            self.config["inference"]["startup_timeout"] = 0.1 if status == "timeout" else 5
            service = StudentService(self.root, self.config)
            with self.subTest(status=status), patch("asyncio.create_subprocess_exec", return_value=proc), \
                 patch("os.killpg", create=True) as terminate, patch("httpx.AsyncClient", side_effect=lambda **kw:
                     client(transport=httpx.MockTransport(respond), **kw)):
                with self.assertRaises((httpx.HTTPStatusError, RuntimeError, TimeoutError)):
                    await service.activate("checkpoint")
                self.assertIsNone(service.active)
                terminate.assert_called_once()
                self.assertEqual(terminate.call_args.args[0], proc.pid)
                proc.wait.assert_awaited_once()

    async def test_duplicate_endpoint_args_fail_before_launch(self):
        self.config["inference"]["extra_args"] = ["--port=9123"]
        with patch("asyncio.create_subprocess_exec") as launch, self.assertRaisesRegex(ValueError, "duplicates"):
            await StudentService(self.root, self.config).activate("checkpoint")
        launch.assert_not_awaited()
