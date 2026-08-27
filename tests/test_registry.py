import unittest

from aidev_lite_sdk.enums import AgentType
from aidev_lite_sdk.services.agent.registry import AgentRegistry


class FakeAgent:
    agent_type = AgentType.CHAT


class TestAgentRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self.registry = AgentRegistry()

    def test_register_and_must_get_agent_class(self) -> None:
        self.registry.register(AgentType.CHAT, FakeAgent)

        self.assertIs(self.registry.must_get(AgentType.CHAT), FakeAgent)

    def test_duplicate_registration_raises_value_error(self) -> None:
        self.registry.register(AgentType.CHAT, FakeAgent)

        with self.assertRaises(ValueError):
            self.registry.register(AgentType.CHAT, FakeAgent)

    def test_missing_registration_raises_runtime_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "not registered"):
            self.registry.must_get(AgentType.FLOW)

    def test_keys_returns_registered_agent_types(self) -> None:
        self.registry.register(AgentType.CHAT, FakeAgent)

        self.assertEqual(self.registry.keys(), [AgentType.CHAT])


if __name__ == "__main__":
    unittest.main()
