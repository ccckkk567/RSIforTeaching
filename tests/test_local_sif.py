import asyncio
import os
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch


@unittest.skipUnless(find_spec("harbor"), "install the pinned Harbor extra to test the environment extension")
class LocalSIFTests(unittest.TestCase):
    def test_mappings_and_incomplete_images(self):
        from rsiforteaching.integrations.local_sif import resolve_sif

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            images = root / "images"
            for dataset, image, relpath in (
                ("swegym", None, "swegym/T.sif"),
                ("swebench-verified", "irrelevant", "swebench-verified/T.sif"),
                ("endless-terminals", None, "endless-terminals/T.sif"),
                ("terminal-bench-2.1", "repo/base", "repo_base_latest.sif"),
                ("terminal-bench-2.1", "repo/base:2", "repo_base_2.sif"),
            ):
                with self.subTest(dataset=dataset, image=image):
                    target = images / relpath
                    target.parent.mkdir(parents=True, exist_ok=True)
                    task_env = root / "relocated" / dataset / "T/environment"
                    with self.assertRaises(FileNotFoundError):
                        resolve_sif(task_env, images, image)
                    target.touch()
                    with self.assertRaises(FileNotFoundError):
                        resolve_sif(task_env, images, image)
                    target.write_bytes(b"fixture")
                    self.assertEqual(resolve_sif(task_env, images, image), target)
            (images / "endless-terminals/T.tmp.sif").write_bytes(b"partial")
            with self.assertRaises(FileNotFoundError):
                resolve_sif(root / "endless-terminals/T.tmp/environment", images, None)
            for environment, base, image in (
                ("unknown/T/environment", images, None), ("swegym/T/tests", images, None),
                ("swegym/T/environment", Path("images"), None),
                ("terminal-bench-2.1/T/environment", images, "docker://repo/base"),
            ):
                with self.assertRaises(ValueError):
                    resolve_sif(root / environment, base, image)

    def test_provider_construction_and_prebuilt_start_path(self):
        from harbor.environments.singularity.singularity import SingularityEnvironment
        from harbor.models.task.config import EnvironmentConfig
        from harbor.models.trial.paths import TrialPaths
        from rsiforteaching.integrations.local_sif import LocalSIFEnvironment

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            expected = root / "org_img_latest.sif"
            expected.write_bytes(b"fixture")
            config = EnvironmentConfig(docker_image="org/img")
            kwargs = dict(environment_dir=root / "tasks/terminal-bench-2.1/T/environment", environment_name="T",
                          trial_paths=TrialPaths(root / "trial"), session_id="trial-fixture", sif_root=root,
                          singularity_image_cache_dir=root / "cache")
            env = LocalSIFEnvironment(task_env_config=config, **kwargs)
            self.assertEqual(config.docker_image, "org/img")
            build = AsyncMock(returncode=0)
            build.communicate.return_value = (None, b"")

            async def server_start():
                for target in ("staging", "root", "opt/rsi-harbor-wheelhouse"):
                    self.assertTrue((env._sif_path / target).is_dir())
                unpack.assert_awaited_once_with("apptainer", "build", "--sandbox", env._sif_path, expected,
                                                stderr=asyncio.subprocess.PIPE)
                raise RuntimeError("reached server start")

            with patch("sys.platform", "linux"), patch.dict(os.environ, RSI_SANDBOX_ROOT=tmp), \
                    patch("asyncio.create_subprocess_exec", return_value=build) as unpack, \
                    patch.object(SingularityEnvironment, "_start_server", side_effect=server_start):
                with self.assertRaisesRegex(RuntimeError, "reached server start"):
                    asyncio.run(env.start(force_build=True))
            self.assertEqual(env._sif_path, expected)
            self.assertTrue(expected.is_file())
            self.assertFalse(list(root.glob("trial-*")))
            with self.assertRaisesRegex(RuntimeError, "GPU"):
                LocalSIFEnvironment(task_env_config=EnvironmentConfig(docker_image="org/img", gpus=1), **kwargs)
