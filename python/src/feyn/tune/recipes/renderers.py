"""Chat renderers: conversations to tokens and per-token loss weights.

Written to produce the same tokens and weights as tinker-cookbook's renderers of the
same name (checked by tests/test_parity.py), which in turn match each model's Hugging
Face chat template. Messages are `{"role", "content"}` dicts; `content` is a string or
a list of `{"type": "text", "text"}` / `{"type": "thinking", "thinking"}` parts, and a
message may carry a `thinking` string or `tool_calls`.
"""

import json
from dataclasses import dataclass
from enum import StrEnum
from functools import lru_cache
from typing import Any

from feyn.tune.types import EncodedTextChunk, ModelInput

Message = dict[str, Any]


class TrainOnWhat(StrEnum):
    LAST_ASSISTANT_MESSAGE = "last_assistant_message"
    LAST_ASSISTANT_TURN = "last_assistant_turn"
    ALL_ASSISTANT_MESSAGES = "all_assistant_messages"
    ALL_MESSAGES = "all_messages"
    ALL_TOKENS = "all_tokens"
    ALL_USER_AND_SYSTEM_MESSAGES = "all_user_and_system_messages"
    CUSTOMIZED = "customized"


class Tokenizer:
    """A Hugging Face `tokenizer.json`, without `transformers`."""

    def __init__(self, tokenizer: Any):
        self._tokenizer = tokenizer

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids

    def decode(self, tokens: list[int], skip_special_tokens: bool = False) -> str:
        return self._tokenizer.decode(list(tokens), skip_special_tokens=skip_special_tokens)


@lru_cache(maxsize=8)
def get_tokenizer(model: str) -> Tokenizer:
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer as HFTokenizer

    return Tokenizer(HFTokenizer.from_file(hf_hub_download(model.split(":")[0], "tokenizer.json")))


def has_thinking(content: Any) -> bool:
    if isinstance(content, list):
        return any(part.get("type") == "thinking" for part in content)
    return "<think>" in (content or "")


def _with_thinking_field(message: Message) -> Message:
    if not message.get("thinking"):
        return message
    content = message.get("content") or ""
    parts = content if isinstance(content, list) else [{"type": "text", "text": content}]
    rest = {k: v for k, v in message.items() if k != "thinking"}
    return {**rest, "content": [{"type": "thinking", "thinking": message["thinking"]}, *parts]}


@dataclass
class _Ctx:
    idx: int
    is_last: bool
    prev: Message | None
    next: Message | None
    last_user_index: int
    in_last_assistant_turn: bool


def _last_user(messages: list[Message]) -> int:
    return max((i for i, m in enumerate(messages) if m["role"] == "user"), default=-1)


def _contexts(messages: list[Message], turn_start: int) -> list[_Ctx]:
    last_user = _last_user(messages)
    return [
        _Ctx(
            idx=i,
            is_last=i == len(messages) - 1,
            prev=messages[i - 1] if i > 0 else None,
            next=messages[i + 1] if i + 1 < len(messages) else None,
            last_user_index=last_user,
            in_last_assistant_turn=i >= turn_start,
        )
        for i in range(len(messages))
    ]


def _tool_call_xml(call: dict[str, Any]) -> str:
    function = call.get("function", call)
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments) if arguments else {}
    lines = [f"<tool_call>\n<function={function['name']}>"]
    for name, value in arguments.items():
        text = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
        lines.append(f"<parameter={name}>\n{text}\n</parameter>")
    lines.append("</function>\n</tool_call>")
    return "\n".join(lines)


class Qwen3_5Renderer:
    """Qwen3.5 with thinking: the generation prompt ends `<|im_start|>assistant\\n<think>\\n`.

    Assistant turns after the last user message get an empty `<think>\\n\\n</think>\\n\\n`
    when they carry no reasoning; reasoning is dropped from earlier assistant turns;
    consecutive tool results share one user block, as in the HF template.
    """

    name = "qwen3_5"
    disables_thinking = False

    def __init__(self, tokenizer: Tokenizer):
        self.tokenizer = tokenizer
        (self._im_end,) = tokenizer.encode("<|im_end|>")
        (self._think_end,) = tokenizer.encode("</think>")
        self._think_prefix = tokenizer.encode("<think>\n")

    def _generation_suffix(self, role: str, idx: int) -> str:
        newline = "\n" if idx > 0 else ""
        think = "<think>\n\n</think>\n\n" if self.disables_thinking else "<think>\n"
        return f"{newline}<|im_start|>{role}\n{think}"

    def _render(self, message: Message, ctx: _Ctx) -> tuple[list[int], list[list[int]]]:
        message = _with_thinking_field(message)
        content = message.get("content") or ""
        if isinstance(content, str):
            content = content.strip()
        role = message["role"]
        is_tool = role == "tool"
        if is_tool and ctx.prev is not None and ctx.prev["role"] == "tool":
            header = "\n"
        else:
            newline = "\n" if ctx.idx > 0 else ""
            header = f"{newline}<|im_start|>{'user' if is_tool else role}\n"
            if role == "assistant" and ctx.idx > ctx.last_user_index and not has_thinking(content):
                header += "<think>\n\n</think>\n\n"
        strip_thinking = role == "assistant" and not ctx.is_last
        if isinstance(content, str):
            parts = [content]
        else:
            parts = []
            for part in content:
                if part["type"] == "text":
                    parts.append(part["text"])
                elif part["type"] == "thinking":
                    if not strip_thinking:
                        parts.append(f"<think>\n{part['thinking']}\n</think>\n\n")
                else:
                    raise ValueError(f"{self.name} renders text only, not {part['type']!r} parts")
        if is_tool:
            parts = ["<tool_response>\n", *parts, "\n</tool_response>"]
        if message.get("tool_calls"):
            if isinstance(content, str):
                visible = bool(content.strip())
            else:
                visible = any(p["type"] == "text" and p["text"].strip() for p in content)
            calls = "\n".join(_tool_call_xml(call) for call in message["tool_calls"])
            parts.append(("\n\n" if visible else "") + calls)
        if not (is_tool and ctx.next is not None and ctx.next["role"] == "tool"):
            parts.append("<|im_end|>")
        output = [self.tokenizer.encode("".join(parts))]
        if role == "assistant" and ctx.is_last:
            prefix = self._generation_suffix("assistant", ctx.idx)
            if header.startswith(prefix):
                rest = header[len(prefix) :]
                if rest:
                    output.insert(0, self.tokenizer.encode(rest))
                header = prefix
        return self.tokenizer.encode(header), output

    def build_generation_prompt(
        self, messages: list[Message], role: str = "assistant", prefill: str | None = None
    ) -> ModelInput:
        """The prompt to sample the next `role` turn from."""
        chunks = []
        for message, ctx in zip(messages, _contexts(messages, _last_user(messages) + 1), strict=True):
            header, output = self._render(message, ctx)
            chunks += [EncodedTextChunk(tokens) for tokens in (header, *output) if tokens]
        chunks.append(EncodedTextChunk(self.tokenizer.encode(self._generation_suffix(role, len(messages)))))
        if prefill:
            chunks.append(EncodedTextChunk(self.tokenizer.encode(prefill)))
        return ModelInput(chunks)

    def build_supervised_example(
        self, messages: list[Message], train_on_what: TrainOnWhat = TrainOnWhat.LAST_ASSISTANT_MESSAGE
    ) -> tuple[ModelInput, list[float]]:
        """Tokens and a loss weight per token (1 on trained message text, 0 elsewhere)."""
        train_on_what = TrainOnWhat(train_on_what)
        chunks: list[list[int]] = []
        weights: list[float] = []
        for message, ctx in zip(messages, _contexts(messages, _last_user(messages[:-1]) + 1), strict=True):
            header, output = self._render(message, ctx)
            chunks.append(header)
            weights += [float(train_on_what == TrainOnWhat.ALL_TOKENS)] * len(header)
            trained = float(_output_is_trained(message, ctx, train_on_what))
            for tokens in output:
                chunks.append(tokens)
                weights += [trained] * len(tokens)
        boundary = _first_trained_index(messages, train_on_what)
        if boundary is not None:
            prompt = self.build_generation_prompt(messages[:boundary]).to_ints()
            tokens = [token for chunk in chunks for token in chunk]
            if tokens[: len(prompt)] == prompt:
                weights[: len(prompt)] = [0.0] * len(prompt)
            elif self.disables_thinking:
                raise ValueError(
                    f"{self.name} closes the think block in its prompt, but this turn has "
                    "reasoning. Use the thinking renderer or drop the reasoning."
                )
        return ModelInput([EncodedTextChunk(tokens) for tokens in chunks if tokens]), weights

    def get_stop_sequences(self) -> list[int]:
        return [self._im_end]

    def parse_response(self, tokens: list[int]) -> tuple[Message, bool]:
        """The sampled assistant message, and whether it ended cleanly on `<|im_end|>`."""
        tokens = list(tokens)
        prefix = self._think_prefix
        if tokens[: len(prefix)] != prefix and self._think_end in tokens:
            tokens = prefix + tokens
        clean = self._im_end in tokens
        if clean:
            tokens = tokens[: tokens.index(self._im_end)]
        text = self.tokenizer.decode(tokens)
        message: Message = {"role": "assistant", "content": text}
        if "</think>" in text and text.lstrip().startswith("<think>"):
            reasoning, _, rest = text.partition("</think>")
            message["thinking"] = reasoning.split("<think>", 1)[1].strip()
            message["content"] = rest.removeprefix("\n\n")
        return message, clean


class Qwen3_5DisableThinkingRenderer(Qwen3_5Renderer):
    """Qwen3.5 with thinking off: the prompt ends `<think>\\n\\n</think>\\n\\n`, so the
    model answers directly. Use it for data without reasoning."""

    name = "qwen3_5_disable_thinking"
    disables_thinking = True


def _output_is_trained(message: Message, ctx: _Ctx, train_on_what: TrainOnWhat) -> bool:
    assistant = message["role"] == "assistant"
    match train_on_what:
        case TrainOnWhat.LAST_ASSISTANT_MESSAGE:
            return ctx.is_last and assistant
        case TrainOnWhat.LAST_ASSISTANT_TURN:
            return assistant and ctx.in_last_assistant_turn
        case TrainOnWhat.ALL_ASSISTANT_MESSAGES:
            return assistant
        case TrainOnWhat.ALL_MESSAGES | TrainOnWhat.ALL_TOKENS:
            return True
        case TrainOnWhat.ALL_USER_AND_SYSTEM_MESSAGES:
            return message["role"] in ("user", "system")
        case TrainOnWhat.CUSTOMIZED:
            return bool(message.get("trainable", False))


def _first_trained_index(messages: list[Message], train_on_what: TrainOnWhat) -> int | None:
    """Where the generation prompt for the trained turn ends, if training targets one turn."""
    if train_on_what == TrainOnWhat.LAST_ASSISTANT_MESSAGE:
        boundary = len(messages) - 1
    elif train_on_what == TrainOnWhat.LAST_ASSISTANT_TURN:
        boundary = _last_user(messages) + 1
    else:
        return None
    if 0 <= boundary < len(messages) and messages[boundary]["role"] == "assistant":
        return boundary
    return None


RENDERERS: dict[str, type[Qwen3_5Renderer]] = {
    Qwen3_5Renderer.name: Qwen3_5Renderer,
    Qwen3_5DisableThinkingRenderer.name: Qwen3_5DisableThinkingRenderer,
}


def recommended_renderer_name(model: str) -> str:
    name = model.split(":")[0].rsplit("/", 1)[-1]
    if name.startswith(("Qwen3.5-", "Qwen3.6-")) and not name.endswith("-Base"):
        return Qwen3_5Renderer.name
    raise ValueError(f"no renderer for {model}; known: {sorted(RENDERERS)}")


def get_renderer(name: str, tokenizer: Tokenizer) -> Qwen3_5Renderer:
    if name not in RENDERERS:
        raise ValueError(f"unknown renderer {name!r}; known: {sorted(RENDERERS)}")
    return RENDERERS[name](tokenizer)
