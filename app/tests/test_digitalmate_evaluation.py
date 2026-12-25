"""The job pin and deployment options reach the installed product ACP client."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from nullius.standard.contract import definitions
from nullius.standard.runner import run as runner


ENTRY = Path(__file__).resolve().parents[1] / "nullius/catalogue/agents/digitalmate"
VERSION = "main-evaluation-v1"


class EvaluationTest(unittest.TestCase):
    def test_job_pin_is_isolated_and_carries_no_other_versions_proofs(self):
        spec = importlib.util.spec_from_file_location("prepare_dm", ENTRY / "evaluation_prepare.py")
        prepare = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prepare)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "job"
            prepare.pin(root, "a" * 40)
            agent = definitions.get("agent", "digitalmate@" + VERSION, str(root))
            self.assertEqual(agent["upstream"]["tested"], "a" * 40)
            self.assertEqual(agent["proven"], {})
            self.assertTrue((Path(agent["_here"]) / "evaluation_agent.py").is_file())
            with self.assertRaises(FileExistsError):
                prepare.pin(root, "b" * 40)
            with self.assertRaises(ValueError):
                prepare.pin(Path(tmp) / "other", "main")

    def test_catalogue_launches_product_with_deployment_provider(self):
        agent = json.loads((ENTRY / "agent.json").read_text())["versions"][VERSION]
        self.assertIn("dm_evaluation.prepare", agent["install"]["commands"][-1])
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "dm_evaluation"
            package.mkdir()
            (package / "acp.py").write_text("import json, sys; print(json.dumps(sys.argv[1:]))")
            args = [s.replace("{here}", str(ENTRY)).replace("{install}", tmp) for s in agent["start"]["acp"]]
            for provider in agent["options"]["search_provider"]["values"]:
                env = dict(os.environ, HOME=tmp, PYTHONPATH=tmp, DM_EVALUATION_SEARCH_PROVIDER=provider)
                env.pop("DM_EVALUATION_TURN_SECONDS", None)
                result = subprocess.check_output([sys.executable, *args[1:]], env=env, text=True)
                self.assertEqual(json.loads(result), ["--source", tmp + "/src", "--search-provider", provider,
                                                     "--evidence", tmp + "/.dm-evaluation"])

    def test_search_provider_values_and_key_forwarding(self):
        agent = definitions.get("agent", "digitalmate@" + VERSION, str(Path(__file__).resolve().parents[1] / "nullius/catalogue"))
        self.assertEqual(agent["options"]["search_provider"]["values"],
                         ["keenable", "keenable_public", "deepseek", "keenable_deepseek"])
        environ = {
            "PATH": "/usr/bin",
            "DIGITALMATE_KEENABLE_API_KEY": "k-secret",
            "DIGITALMATE_DEEPSEEK_SEARCH_API_KEY": "d-secret",
        }
        expected = {
            "keenable": {"DIGITALMATE_KEENABLE_API_KEY": "k-secret"},
            "keenable_public": {},
            "deepseek": {"DIGITALMATE_DEEPSEEK_SEARCH_API_KEY": "d-secret"},
            "keenable_deepseek": {
                "DIGITALMATE_KEENABLE_API_KEY": "k-secret",
                "DIGITALMATE_DEEPSEEK_SEARCH_API_KEY": "d-secret",
            },
        }
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, environ, clear=True):
            for provider, keys in expected.items():
                got = runner.agent_env(agent, tmp, tmp, "http://relay/v1", "m-1", {"search_provider": provider})
                forwarded = {k: got[k] for k in ("DIGITALMATE_KEENABLE_API_KEY", "DIGITALMATE_DEEPSEEK_SEARCH_API_KEY") if k in got}
                self.assertEqual(forwarded, keys, provider)
            other = dict(agent, key="other")
            got_other = runner.agent_env(other, tmp, tmp, "http://relay/v1", "m-1", {"search_provider": "keenable_deepseek"})
            self.assertNotIn("DIGITALMATE_KEENABLE_API_KEY", got_other)
            self.assertNotIn("DIGITALMATE_DEEPSEEK_SEARCH_API_KEY", got_other)
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {"PATH": "/usr/bin", "DIGITALMATE_KEENABLE_API_KEY": "  "}, clear=True):
            got_blank = runner.agent_env(agent, tmp, tmp, "http://relay/v1", "m-1", {"search_provider": "keenable_deepseek"})
            self.assertNotIn("DIGITALMATE_KEENABLE_API_KEY", got_blank)
            self.assertNotIn("DIGITALMATE_DEEPSEEK_SEARCH_API_KEY", got_blank)
