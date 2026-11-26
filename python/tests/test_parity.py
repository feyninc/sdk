"""feyn.tune against the reference Tinker SDK and tinker-cookbook (`uv sync --group parity`)."""

import json
import math

import pytest

tinker = pytest.importorskip("tinker")
pytest.importorskip("tinker_cookbook")

from tinker.proto import request_conv, response_conv
from tinker.proto import tinker_public_pb2 as pb

from feyn.tune import _proto
from feyn.tune.types import Datum, ModelInput, TensorData

MODEL = "Qwen/Qwen3.5-9B"


def test_forward_backward_request_matches_tinker():
    ours = Datum(
        ModelInput.from_ints([1, 2, 300000]),
        {"target_tokens": [2, 300000, 5], "weights": TensorData([0.0, 0.5, 0.5], "float32", [3])},
    )
    theirs = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2, 300000]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData(data=[2, 300000, 5], dtype="int64", shape=[3]),
            "weights": tinker.TensorData(data=[0.0, 0.5, 0.5], dtype="float32", shape=[3]),
        },
    )
    for forward_only, config in ((False, None), (True, {"clip_low_threshold": 0.2})):
        request = tinker.types.ForwardBackwardRequest(
            model_id="model_1",
            seq_id=7,
            forward_backward_input=tinker.types.ForwardBackwardInput(
                data=[theirs], loss_fn="cross_entropy", loss_fn_config=config
            ),
        )
        expected = request_conv.forward_backward_request_to_proto(request)
        expected.forward_only = forward_only
        got = pb.ForwardBackwardRequest()
        got.ParseFromString(
            _proto.encode_forward_backward("model_1", [ours], "cross_entropy", config, 7, forward_only)
        )
        assert got == expected


def test_responses_decode_like_tinker():
    fb = pb.ForwardBackwardOutput(loss_fn_output_type="tinker.types:ArrayRecord")
    fb.metrics["loss:sum"] = 3.25
    record = fb.loss_fn_outputs.add(num_datums=2)
    import numpy as np

    values = np.array([-0.25, -1.5, -3.0], dtype=np.float32)
    record.fields["logprobs"].data = values.tobytes()
    record.fields["logprobs"].offsets = np.array([0, 8, 12], dtype=np.int64).tobytes()
    record.fields["logprobs"].dtype = pb.DTYPE_FLOAT32
    theirs = response_conv.deserialize_forward_backward_output(fb.SerializeToString())
    ours = _proto.decode_forward_backward_output(fb.SerializeToString())
    assert ours.metrics == theirs.metrics
    assert ours.loss_fn_output_type == theirs.loss_fn_output_type
    assert [o["logprobs"].data for o in ours.loss_fn_outputs] == [
        o["logprobs"].tolist() for o in theirs.loss_fn_outputs
    ]

    sample = pb.SampleResponse(prompt_cache_hit_tokens=4)
    seq = sample.sequences.add(stop_reason=pb.STOP_REASON_STOP)
    seq.tokens = np.array([5, 151645], dtype=np.int32).tobytes()
    seq.logprobs = np.array([-0.5, -0.125], dtype=np.float32).tobytes()
    sample.prompt_logprobs = np.array([np.nan, -2.0], dtype=np.float32).tobytes()
    theirs = response_conv.deserialize_sample_response(sample.SerializeToString())
    ours = _proto.decode_sample_response(sample.SerializeToString())
    assert ours.sequences[0].tokens == theirs.sequences[0].tokens
    assert ours.sequences[0].logprobs == theirs.sequences[0].logprobs
    assert ours.sequences[0].stop_reason == theirs.sequences[0].stop_reason
    assert ours.prompt_cache_hit_tokens == 4
    assert ours.prompt_logprobs[0] is None and ours.prompt_logprobs[1] == -2.0


CONVERSATIONS = [
    [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello there"}],
    [
        {"role": "system", "content": "be terse"},
        {"role": "user", "content": " q1 "},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2"},
        {"role": "assistant", "content": "a2\n"},
    ],
    [
        {"role": "user", "content": "x"},
        {
            "role": "assistant",
            "content": [{"type": "thinking", "thinking": "hmm"}, {"type": "text", "text": "ans"}],
        },
    ],
    [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "<think>\nr\n</think>\n\nans"},
        {"role": "user", "content": "y"},
        {"role": "assistant", "content": "z"},
    ],
    [
        {"role": "user", "content": "run ls"},
        {
            "role": "assistant",
            "content": "ok",
            "tool_calls": [
                {"function": {"name": "bash", "arguments": json.dumps({"cmd": "ls", "n": 3, "f": True})}}
            ],
        },
        {"role": "tool", "content": "a.txt"},
        {"role": "tool", "content": "b.txt"},
        {"role": "assistant", "content": "done"},
    ],
    [
        {"role": "user", "content": "u"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "content": "r"},
        {"role": "assistant", "content": "fin"},
    ],
]
TRAIN_ON = ["last_assistant_message", "all_assistant_messages", "last_assistant_turn", "all_messages"]


def _cookbook_messages(conversation):
    from tinker_cookbook.renderers.base import ToolCall

    out = []
    for message in conversation:
        if "tool_calls" in message:
            calls = [
                ToolCall(
                    function=ToolCall.FunctionBody(
                        name=c["function"]["name"], arguments=c["function"]["arguments"]
                    )
                )
                for c in message["tool_calls"]
            ]
            message = {**message, "tool_calls": calls}
        out.append(message)
    return out


@pytest.fixture(scope="module")
def tokenizers():
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    from feyn.tune.recipes.renderers import get_tokenizer as ours

    try:
        return get_tokenizer(MODEL), ours(MODEL)
    except (OSError, ValueError) as error:  # offline
        pytest.skip(f"cannot load the {MODEL} tokenizer: {error}")


@pytest.mark.parametrize("name", ["qwen3_5", "qwen3_5_disable_thinking"])
def test_renderers_match_cookbook(tokenizers, name):
    from tinker_cookbook import renderers as cookbook
    from tinker_cookbook.supervised.data import conversation_to_datum as cookbook_datum

    from feyn.tune.recipes import renderers, supervised

    theirs = cookbook.get_renderer(name, tokenizers[0])
    ours = renderers.get_renderer(name, tokenizers[1])
    for conversation in CONVERSATIONS:
        prompt = conversation[:-1]
        assert (
            ours.build_generation_prompt(prompt).to_ints()
            == theirs.build_generation_prompt(_cookbook_messages(prompt)).to_ints()
        )
        for train_on in TRAIN_ON:
            try:
                expected = cookbook_datum(
                    _cookbook_messages(conversation), theirs, None, cookbook.TrainOnWhat(train_on)
                )
            except cookbook.RendererError:
                with pytest.raises(ValueError):
                    supervised.conversation_to_datum(
                        conversation, ours, None, renderers.TrainOnWhat(train_on)
                    )
                continue
            got = supervised.conversation_to_datum(conversation, ours, None, renderers.TrainOnWhat(train_on))
            assert got.model_input.to_ints() == expected.model_input.to_ints()
            assert (
                got.loss_fn_inputs["target_tokens"].data == expected.loss_fn_inputs["target_tokens"].tolist()
            )
            want = expected.loss_fn_inputs["weights"].tolist()
            assert all(
                math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
                for a, b in zip(got.loss_fn_inputs["weights"].data, want, strict=True)
            )
    for text in [
        "hello<|im_end|>",
        "<think>\nr\n</think>\n\nans<|im_end|>",
        "r\n</think>\n\nans<|im_end|>",
        "cut",
    ]:
        tokens = tokenizers[0].encode(text, add_special_tokens=False)
        message, _ = theirs.parse_response(tokens)
        assert ours.parse_response(tokens)[0]["content"] == cookbook.get_text_content(message)


def test_lr_matches_cookbook():
    from tinker_cookbook import hyperparam_utils

    from feyn.tune.recipes.supervised import get_lr

    for model in ("Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B", "Qwen/Qwen3.5-35B-A3B"):
        assert math.isclose(get_lr(model), hyperparam_utils.get_lr(model))
