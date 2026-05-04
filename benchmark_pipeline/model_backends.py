from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional
from urllib import request


@dataclass
class GenerationConfig:
    temperature: float = 0.0
    max_new_tokens: int = 32768


class BaseBackend:
    def generate(self, user_prompt: str, system_prompt: str, config: GenerationConfig) -> str:
        raise NotImplementedError


class OpenAICompatibleBackend(BaseBackend):
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        from openai import OpenAI

        resolved_api_key = api_key or os.getenv(api_key_env or "OPENAI_API_KEY")
        if resolved_api_key:
            resolved_api_key = resolved_api_key.strip()
        if not resolved_api_key:
            raise ValueError(
                f"Missing API key. Provide --api-key or set environment variable {api_key_env or 'OPENAI_API_KEY'}."
            )

        timeout = float(os.getenv("OPENAI_TIMEOUT", "180"))
        max_retries = int(os.getenv("OPENAI_MAX_RETRIES", "0"))
        client_kwargs = {"api_key": resolved_api_key, "timeout": timeout, "max_retries": max_retries}
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = OpenAI(**client_kwargs)
        self.model_name = model_name

    def generate(self, user_prompt: str, system_prompt: str, config: GenerationConfig) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            temperature=config.temperature,
            max_tokens=config.max_new_tokens,
        )
        message = response.choices[0].message
        content = (message.content or "").strip()

        reasoning_content = ""
        if hasattr(message, "reasoning_content") and getattr(message, "reasoning_content"):
            reasoning_content = getattr(message, "reasoning_content").strip()
        else:
            model_extra = getattr(message, "model_extra", None) or {}
            reasoning_content = str(model_extra.get("reasoning_content", "")).strip()

        if reasoning_content and content:
            return f"{reasoning_content}\n\n{content}"
        if reasoning_content:
            return reasoning_content
        return content


class AnthropicMessagesBackend(BaseBackend):
    def __init__(
        self,
        model_name: str,
        api_key: Optional[str] = None,
        api_key_env: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        resolved_api_key = (
            api_key
            or os.getenv(api_key_env or "ANTHROPIC_API_KEY")
            or os.getenv("ANTHROPIC_AUTH_TOKEN")
        )
        if resolved_api_key:
            resolved_api_key = resolved_api_key.strip()
        if not resolved_api_key:
            raise ValueError(
                f"Missing API key. Provide --api-key or set environment variable {api_key_env or 'ANTHROPIC_API_KEY'}."
            )

        self.api_key = resolved_api_key
        self.base_url = (base_url or "https://api.anthropic.com").rstrip("/")
        self.model_name = model_name
        self.timeout = float(os.getenv("ANTHROPIC_TIMEOUT", "180"))

    def generate(self, user_prompt: str, system_prompt: str, config: GenerationConfig) -> str:
        payload = {
            "model": self.model_name,
            "max_tokens": config.max_new_tokens,
            "temperature": config.temperature,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        if system_prompt:
            payload["system"] = system_prompt

        http_request = request.Request(
            f"{self.base_url}/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
                "user-agent": os.getenv("ANTHROPIC_USER_AGENT", "anthropic-python/0.72.0"),
            },
        )
        with request.urlopen(http_request, timeout=self.timeout) as response:
            response_payload = json.loads(response.read().decode("utf-8"))

        content_parts = []
        for item in response_payload.get("content", []):
            if isinstance(item, dict) and item.get("type") == "text":
                content_parts.append(item.get("text", ""))
        return "\n".join(part for part in content_parts if part).strip()


class LocalHFBackend(BaseBackend):
    def __init__(
        self,
        model_name_or_path: str,
        dtype: str = "auto",
        device_map: str = "auto",
        trust_remote_code: bool = False,
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "auto": "auto",
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
            "float32": torch.float32,
        }
        if dtype not in dtype_map:
            raise ValueError(f"Unsupported dtype: {dtype}")

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
            use_fast=False,
        )

        model_kwargs = {
            "device_map": device_map,
            "trust_remote_code": trust_remote_code,
        }
        if dtype_map[dtype] != "auto":
            model_kwargs["torch_dtype"] = dtype_map[dtype]

        self.model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **model_kwargs)
        self.model_name = model_name_or_path

        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id or self.tokenizer.unk_token_id

    def generate(self, user_prompt: str, system_prompt: str, config: GenerationConfig) -> str:
        if hasattr(self.model, "HuatuoChat"):
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            return self.model.HuatuoChat(self.tokenizer, messages).strip()

        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": user_prompt})
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            if system_prompt:
                prompt = f"System: {system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"
            else:
                prompt = f"User: {user_prompt}\n\nAssistant:"

        model_inputs = self.tokenizer(prompt, return_tensors="pt")
        model_inputs = {key: value.to(self.model.device) for key, value in model_inputs.items()}

        generated = self.model.generate(
            **model_inputs,
            max_new_tokens=config.max_new_tokens,
            do_sample=config.temperature > 0,
            temperature=max(config.temperature, 1e-5),
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        new_tokens = generated[0][model_inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def build_backend(
    provider: str,
    model_name: str,
    api_key: Optional[str] = None,
    api_key_env: Optional[str] = None,
    base_url: Optional[str] = None,
    dtype: str = "auto",
    device_map: str = "auto",
    trust_remote_code: bool = False,
) -> BaseBackend:
    if provider == "openai-compatible":
        return OpenAICompatibleBackend(
            model_name=model_name,
            api_key=api_key,
            api_key_env=api_key_env,
            base_url=base_url,
        )
    if provider == "anthropic-messages":
        return AnthropicMessagesBackend(
            model_name=model_name,
            api_key=api_key,
            api_key_env=api_key_env,
            base_url=base_url,
        )
    if provider == "local-hf":
        return LocalHFBackend(
            model_name_or_path=model_name,
            dtype=dtype,
            device_map=device_map,
            trust_remote_code=trust_remote_code,
        )
    raise ValueError(f"Unsupported provider: {provider}")
