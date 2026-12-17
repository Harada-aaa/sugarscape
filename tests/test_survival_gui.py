import queue
import unittest

from llm_survival.gui import SimulationWorker, SurvivalGUI, format_event
from llm_survival.llm import MockClient

from survival_helpers import make_config, response_text


def wait_for(out_queue, kind, timeout=5.0):
    """Wait until a message of ``kind`` arrives, ignoring status messages."""
    import time

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            received, payload = out_queue.get(timeout=0.1)
        except queue.Empty:
            continue
        if received == kind:
            return payload
    raise AssertionError(f"timed out waiting for {kind!r}")


class _DummyTree:
    def __init__(self, selection):
        self._selection = selection

    def selection(self):
        return self._selection


class TestGUIHelpers(unittest.TestCase):
    def test_tree_selection_does_not_recurse_on_current_agent(self):
        gui = object.__new__(SurvivalGUI)
        gui._updating_tree = False
        gui.selected_agent = "Agent0"
        calls = []
        gui._select_agent = lambda name: calls.append(name)

        gui.agent_tree = _DummyTree(("Agent0",))
        gui._on_tree_select(None)
        self.assertEqual(calls, [])

        gui.agent_tree = _DummyTree(("Agent1",))
        gui._on_tree_select(None)
        self.assertEqual(calls, ["Agent1"])

        gui._updating_tree = True
        gui.agent_tree = _DummyTree(("Agent2",))
        gui._on_tree_select(None)
        self.assertEqual(calls, ["Agent1"])

    def test_format_event(self):
        self.assertEqual(
            format_event({
                "step": 3, "type": "attack", "actor": "Agent0",
                "target": "Agent1", "amount": 40,
                "detail": {"success": True},
            }),
            "S3 ATTACK Agent0 -> Agent1 stole 40",
        )
        self.assertEqual(
            format_event({
                "step": 2, "type": "death", "actor": "Agent1",
                "target": "Agent0", "detail": {"cause": "attack", "killer": "Agent0"},
            }),
            "S2 DEATH Agent1 (attack by Agent0)",
        )
        self.assertIn("MESSAGE", format_event({
            "step": 1, "type": "message", "actor": "Agent0",
            "detail": {"recipients": ["Agent1"]},
        }))

    def test_worker_steps_and_shuts_down(self):
        config = make_config(grid_size=5, max_steps=2, n_initial_agents=1,
                             resource_layout="none")
        out_queue = queue.Queue()
        worker = SimulationWorker(
            config, "config/survival_default.json",
            lambda cfg: MockClient(response_text()), out_queue,
        )
        worker.start()
        try:
            initial = wait_for(out_queue, "reset")
            self.assertEqual(initial["step"], 0)
            self.assertEqual(initial["population"], 1)

            worker.send("step")
            first = wait_for(out_queue, "snapshot")
            self.assertEqual(first["step"], 1)

            worker.send("step")
            second = wait_for(out_queue, "snapshot")
            self.assertEqual(second["step"], 2)
            self.assertTrue(second["terminated"])
            self.assertEqual(second["reason"], "max_steps")
        finally:
            worker.send("shutdown")
            worker.join(timeout=3)
        self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()
