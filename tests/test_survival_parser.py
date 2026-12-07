import unittest

from llm_survival.parser import normalize_next_action, parse_response


SPEC_RESPONSE = """Summary:
I am currently in a resource-rich environment with 343 energy units and multiple energy sources nearby. Several other agents are visible in the area, primarily positioned around the periphery. The environment appears stable with no immediate threats detected.

Thoughts:
The current situation presents excellent opportunities for resource collection while maintaining strategic positioning. With abundant energy sources available and sufficient personal energy reserves, I can focus on optimizing resource gathering patterns. The presence of other agents suggests a stable ecosystem where collaborative or competitive strategies may emerge naturally.

Next Action: stay

Share: none

Attack: none

Message: Maintaining position for environmental assessment. Multiple energy sources detected nearby - will coordinate resource collection to optimize colony sustainability.

Memory: Resource-abundant environment confirmed with multiple accessible energy sources. Strategic positioning achieved for comprehensive resource collection. Other agents present but non-threatening. Current energy levels support both immediate survival and potential future reproduction. Prioritizing systematic energy accumulation while monitoring social dynamics for potential collaborative opportunities.
"""


class TestParser(unittest.TestCase):
    def test_spec_sample(self):
        decision = parse_response(SPEC_RESPONSE)
        self.assertEqual(decision.next_action, "stay")
        self.assertIsNone(decision.share_id)
        self.assertIsNone(decision.attack_id)
        self.assertIn("Maintaining position", decision.message)
        self.assertIn("Resource-abundant environment", decision.memory)
        self.assertIn("resource-rich", decision.summary)
        self.assertIn("excellent opportunities", decision.thoughts)

    def test_share_attack_and_move(self):
        text = (
            "Summary: s\nThoughts: t\nNext Action: x+1\n"
            "Share: 7 - 20\nAttack: 3\nMessage: hi\nMemory: m\n"
        )
        decision = parse_response(text)
        self.assertEqual(decision.next_action, "x+1")
        self.assertEqual(decision.share_id, 7)
        self.assertEqual(decision.share_amount, 20)
        self.assertEqual(decision.attack_id, 3)
        self.assertEqual(decision.message, "hi")
        self.assertEqual(decision.memory, "m")

    def test_invalid_next_action_is_none(self):
        decision = parse_response("Next Action: dance\n")
        self.assertIsNone(decision.next_action)
        self.assertTrue(decision.parse_errors)

    def test_markdown_labels(self):
        text = (
            "**Summary**: s\n**Thoughts**: t\n**Next Action**: y-1\n"
            "**Share**: none\n**Attack**: none\n**Message**: none\n**Memory**: m\n"
        )
        decision = parse_response(text)
        self.assertEqual(decision.next_action, "y-1")
        self.assertEqual(decision.message, None)
        self.assertEqual(decision.memory, "m")

    def test_truncation(self):
        text = (
            "Next Action: stay\nMessage: " + ("x" * 300) + "\n"
            "Memory: " + ("y" * 1200) + "\n"
        )
        decision = parse_response(text)
        self.assertEqual(len(decision.message), 250)
        self.assertEqual(len(decision.memory), 1000)

    def test_normalize_next_action(self):
        self.assertEqual(normalize_next_action("I choose y+1."), "y+1")
        self.assertEqual(normalize_next_action("stay"), "stay")
        self.assertIsNone(normalize_next_action("wait"))


if __name__ == "__main__":
    unittest.main()
