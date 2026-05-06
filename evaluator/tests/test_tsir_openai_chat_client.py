from __future__ import annotations

from types import SimpleNamespace
import unittest

from pydantic import BaseModel

from evaluator.model_configs import ModelConfig
from evaluator.tsir_openai_chat_client import OpenAIChatStructuredClient
from tsir_agent.schemas import Answer, PlannerDecision


class _ToySchema(BaseModel):
    label: str
    confidence: float


class _FakeCompletions:
    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.requests: list[dict] = []

    def create(self, **kwargs):
        self.requests.append(kwargs)
        text = self.responses.pop(0)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(content=text),
                )
            ]
        )


class _FakeClient:
    def __init__(self, responses: list[str]) -> None:
        self.completions = _FakeCompletions(responses)
        self.chat = SimpleNamespace(completions=self.completions)


def _config() -> ModelConfig:
    return ModelConfig(
        name="fake_openai_chat",
        provider="openai_chat",
        base_model="fake-model",
        renderer=None,
        prompt_builder="default",
        temperature=0.0,
        top_p=0.9,
        top_k=None,
        max_tokens=128,
        base_seed=123,
        api_base_url="https://example.test/v1",
        api_key_env="FAKE_API_KEY",
        extra_body={"thinking": {"type": "disabled"}},
    )


class OpenAIChatStructuredClientTests(unittest.TestCase):
    def test_structured_parses_valid_json(self) -> None:
        fake = _FakeClient(['{"label":"A","confidence":0.8}'])
        client = OpenAIChatStructuredClient(config=_config(), client=fake)

        result = client.structured("system", "user", _ToySchema)

        self.assertEqual(result.label, "A")
        self.assertEqual(result.confidence, 0.8)
        request = fake.completions.requests[0]
        self.assertEqual(request["model"], "fake-model")
        self.assertEqual(request["temperature"], 0.0)
        self.assertEqual(request["seed"], 123)
        self.assertEqual(request["top_p"], 0.9)
        self.assertEqual(request["max_tokens"], 128)
        self.assertEqual(request["extra_body"], {"thinking": {"type": "disabled"}})

    def test_structured_repairs_once_after_invalid_output(self) -> None:
        fake = _FakeClient(["not json", '{"label":"B","confidence":0.4}'])
        client = OpenAIChatStructuredClient(config=_config(), client=fake, max_structured_retries=1)

        result = client.structured("system", "user", _ToySchema)

        self.assertEqual(result.label, "B")
        self.assertEqual(len(fake.completions.requests), 2)
        self.assertEqual(fake.completions.requests[0]["seed"], 123)
        self.assertEqual(fake.completions.requests[1]["seed"], 123)
        repair_user = fake.completions.requests[1]["messages"][1]["content"]
        self.assertIn("previous response did not validate", repair_user.lower())

    def test_use_seed_overrides_base_seed(self) -> None:
        fake = _FakeClient(['{"label":"C","confidence":0.5}'])
        client = OpenAIChatStructuredClient(config=_config(), client=fake)

        with client.use_seed(999):
            result = client.structured("system", "user", _ToySchema)

        self.assertEqual(result.label, "C")
        self.assertEqual(fake.completions.requests[0]["seed"], 999)

    def test_chat_returns_message_text(self) -> None:
        fake = _FakeClient(["hello"])
        client = OpenAIChatStructuredClient(config=_config(), client=fake)

        self.assertEqual(client.chat("system", "user"), "hello")
        self.assertEqual(fake.completions.requests[0]["seed"], 123)

    def test_structured_validates_tsir_discriminated_union(self) -> None:
        fake = _FakeClient(['{"action":{"kind":"answer","label":"A","rationale":"done"}}'])
        client = OpenAIChatStructuredClient(config=_config(), client=fake)

        result = client.structured("system", "user", PlannerDecision)

        self.assertIsInstance(result.action, Answer)
        self.assertEqual(result.action.label, "A")


if __name__ == "__main__":
    unittest.main()
