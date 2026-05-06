from __future__ import annotations

import asyncio
from types import SimpleNamespace
import unittest

from evaluator.api_clients.openai_chat_client import OpenAIChatApiClient
from evaluator.model_configs import ModelConfig


class _FakeCompletions:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def create(self, **kwargs):
        self.requests.append(kwargs)
        return SimpleNamespace(
            id="chatcmpl-test",
            model=kwargs["model"],
            usage=SimpleNamespace(model_dump=lambda mode, exclude_none: {"total_tokens": 3}),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=SimpleNamespace(
                        model_dump=lambda mode, exclude_none: {
                            "role": "assistant",
                            "content": "A",
                        }
                    ),
                )
            ],
        )


class _FakeClient:
    def __init__(self) -> None:
        self.completions = _FakeCompletions()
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


class OpenAIChatApiClientTests(unittest.TestCase):
    def test_sample_messages_passes_seed_and_config_params(self) -> None:
        fake = _FakeClient()
        api_client = OpenAIChatApiClient(config=_config(), client=fake)

        response = asyncio.run(
            api_client.sample_messages(
                [{"role": "user", "content": "question"}],
                seed=777,
                semaphore=asyncio.Semaphore(1),
            )
        )

        self.assertEqual(response.parsed_text, "A")
        request = fake.completions.requests[0]
        self.assertEqual(request["model"], "fake-model")
        self.assertEqual(request["temperature"], 0.0)
        self.assertEqual(request["seed"], 777)
        self.assertEqual(request["top_p"], 0.9)
        self.assertEqual(request["max_tokens"], 128)
        self.assertEqual(request["extra_body"], {"thinking": {"type": "disabled"}})
        self.assertNotIn("tools", request)

    def test_sample_messages_adds_tools_when_enabled(self) -> None:
        fake = _FakeClient()
        api_client = OpenAIChatApiClient(config=_config(), client=fake)

        asyncio.run(
            api_client.sample_messages(
                [{"role": "user", "content": "question"}],
                seed=888,
                semaphore=asyncio.Semaphore(1),
                tools_enabled=True,
            )
        )

        request = fake.completions.requests[0]
        self.assertEqual(request["seed"], 888)
        self.assertEqual(request["tool_choice"], "auto")
        self.assertIn("tools", request)


if __name__ == "__main__":
    unittest.main()
