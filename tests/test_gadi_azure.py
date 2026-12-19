import asyncio
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from scripts.pbs import azure_worker
from rsiforteaching.attempts import current_attempt
from rsiforteaching.integrations import azure_openai, gadi_azure
from rsiforteaching.state import read


class GadiAzureTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict(os.environ, RSI_GADI_AZURE_DIR=str(self.root)))
        os.environ.pop("AZURE_OPENAI_API_KEY", None)
        self.enterContext(patch.dict(sys.modules, {
            "openai": SimpleNamespace(APIStatusError=LookupError, APIConnectionError=ConnectionError),
            "tiktoken": SimpleNamespace(get_encoding=lambda _: SimpleNamespace(encode_ordinary=list))}))
        self.direct = self.enterContext(patch.object(azure_openai, "_client", side_effect=AssertionError))
        self.create = AsyncMock()
        self.client = SimpleNamespace(responses=SimpleNamespace(create=self.create))
        self.config = dict(model="mock", sampling=dict(max_tokens=128), reasoning=dict(effort="medium"),
                           context_length=4096, budget_safety_tokens=0)
        self.fmt = dict(type="json_schema", name="post", schema=dict(type="object"), strict=True)
        self.addCleanup(current_attempt.reset, current_attempt.set(self.root / "attempt"))
        self.enterContext(patch.object(gadi_azure, "HEARTBEAT", 0.05))
        self.enterContext(patch.object(gadi_azure, "TOTAL_TIMEOUT", 5))

    async def start(self, name):
        instance = self.root / name
        instance.mkdir()
        stop = asyncio.Event()
        worker = asyncio.create_task(azure_worker.serve(instance, self.client, "mock", stop, 2, 1))
        self.addAsyncCleanup(self.shutdown, stop, worker)
        async with asyncio.timeout(2):
            while not (self.root / "worker.json").exists():
                await asyncio.sleep(0.01)
        return instance, stop, worker

    async def shutdown(self, stop, worker):
        stop.set()
        await worker

    async def call(self, text):
        messages = [dict(role="system", content="s" * 1030), dict(role="user", content=text)]
        return await azure_openai.generate(self.config, messages, clients={}, cache_cuts=[1], text_format=self.fmt)

    async def test_jobs(self):
        instance, _, _ = await self.start("worker-one")
        finished = []
        release = asyncio.Event()
        active = set()

        async def create(**params):
            text = "".join(block["text"] for block in params["input"][-1]["content"])
            self.assertNotIn(text[0], active)
            active.add(text[0])
            self.assertLessEqual(len(active), 2)
            self.assertEqual(params["text"]["format"], self.fmt)
            self.assertEqual(params["extra_body"]["prompt_cache_options"], dict(mode="explicit", ttl="30m"))
            self.assertFalse(params["store"])
            if text.startswith("A"):
                await asyncio.wait_for(release.wait(), 2)
            else:
                release.set()
            finished.append(text)
            active.remove(text[0])
            output = [dict(type="message", content=[dict(type="output_text", text=text)])]
            return SimpleNamespace(model_dump=lambda **kw: dict(status="completed", output=output,
                                   usage=dict(input_tokens=42, input_tokens_details=dict(cached_tokens=12))))

        self.create.side_effect = create
        os.environ["PBS_JOBID"] = "1.gadi-pbs"
        tasks = [asyncio.create_task(self.call(text)) for text in ("A1", "A2")]
        async with asyncio.timeout(2):
            while len(list((instance / "1.gadi-pbs").glob("*/*.json"))) < 2:
                await asyncio.sleep(0.01)
        os.environ["PBS_JOBID"] = "2.gadi-pbs"
        replies = await asyncio.gather(*tasks, self.call("B1"))
        self.assertEqual(finished[0], "B1")
        self.assertEqual([r.response.content for r in replies], ["A1", "A2", "B1"])
        for r in replies:
            self.assertEqual((r.usage["prompt_tokens"], r.usage["cached_tokens"]), (42, 12))
            self.assertEqual(r.usage["seconds"], r.usage["total_seconds"])
            for field in ("queue_seconds", "api_seconds", "transport_seconds"):
                self.assertGreaterEqual(r.usage[field], 0)
        self.direct.assert_not_called()
        self.assertEqual(self.create.await_count, 3)
        self.assertFalse(list(instance.glob("*/*/*.json")))

    async def test_lost_result(self):
        instance, stop, worker = await self.start("worker-old")
        os.environ["PBS_JOBID"] = "3.gadi-pbs"
        self.create.return_value = SimpleNamespace(model_dump=lambda **kw: {"status": "completed"})
        with patch.object(azure_worker, "finish", side_effect=OSError("lost")):
            task = asyncio.create_task(self.call("lost"))
            async with asyncio.timeout(2):
                while not self.create.await_count:
                    await asyncio.sleep(0.01)
            await self.shutdown(stop, worker)
        old, = instance.glob("*/processing/*.json")
        self.assertEqual(read(old)["attempt_id"], "attempt")
        new, _, _ = await self.start("worker-new")
        with self.assertRaisesRegex(RuntimeError, old.stem + " uncertain"):
            await task
        self.assertFalse(list(new.iterdir()))
        self.assertEqual(self.create.await_count, 1)
        self.direct.assert_not_called()
