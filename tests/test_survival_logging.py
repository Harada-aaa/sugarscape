import json
import os
import tempfile
import unittest

from llm_survival.config import SurvivalConfig
from llm_survival.logging import NullLogger, SurvivalLogger


class TestLogging(unittest.TestCase):
    def test_null_logger_is_noop(self):
        logger = NullLogger()
        logger.log_run("system")
        logger.log_llm(1, "Agent0", 1, "system", "user", "response", None, 1.0)
        logger.log_step(1, 1, ["Agent0"], [], [], [])
        logger.log_end(1, "max_steps", [])
        logger.close()

    def test_jsonl_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "run.jsonl")
            config = SurvivalConfig(logfile=path, log_format="jsonl")
            logger = SurvivalLogger(config)
            logger.log_run("system prompt")
            logger.log_llm(1, "Agent0", 1, "system prompt", "user prompt",
                           "response text", None, 12.5)
            logger.log_step(1, 1, ["Agent0"], [[1, 2]], [{"name": "Agent0"}],
                            [{"type": "stay"}])
            logger.log_end(1, "max_steps", [{"name": "Agent0"}])
            logger.close()

            with open(path, encoding="utf-8") as log_file:
                records = [json.loads(line) for line in log_file if line.strip()]
            self.assertEqual([record["type"] for record in records],
                             ["run", "llm", "step", "end"])
            self.assertEqual(records[0]["seed"], config.seed)
            self.assertEqual(records[1]["latency_ms"], 12.5)

    def test_json_array_format(self):
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "run.json")
            config = SurvivalConfig(logfile=path, log_format="json")
            logger = SurvivalLogger(config)
            logger.log_run("system")
            logger.log_end(0, "max_steps", [])
            logger.close()

            with open(path, encoding="utf-8") as log_file:
                records = json.load(log_file)
            self.assertEqual([record["type"] for record in records], ["run", "end"])


if __name__ == "__main__":
    unittest.main()
