import base64
import io
import json
import urllib.parse
from pathlib import Path

import pytest
from PIL import Image

from feyn.tune import EncodedTextChunk, ImageChunk, ModelInput
from feyn.tune._proto import _chunk
from feyn.tune.recipes import ImageProcessor, conversation_to_datum, load_conversations
from feyn.tune.recipes.renderers import Qwen3_5Renderer, Tokenizer
from feyn.tune.recipes.supervised import datum_from_model_input_weights

QWEN = ImageProcessor(patch_size=16, merge_size=2, min_pixels=65536, max_pixels=16777216)


class CharTokenizer(Tokenizer):
    """One token per character, so rendered text is easy to read back."""

    def __init__(self) -> None:
        super().__init__(None)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(c) for c in text]

    def decode(self, tokens: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(map(chr, tokens))


class SpecialTokenizer(CharTokenizer):
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        specials = {"<|im_end|>": [1], "</think>": [2]}
        return specials.get(text) or super().encode(text)


def _png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "red").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.mark.parametrize(("size", "tokens"), [((256, 256), 64), ((32, 32), 64), ((1024, 512), 512)])
def test_image_tokens_follow_qwen_resize(size: tuple[int, int], tokens: int) -> None:
    assert QWEN.num_tokens(*size) == tokens


def test_image_chunk_json_and_proto() -> None:
    chunk = ImageChunk(b"png", "png", expected_tokens=3)
    assert chunk.to_json() == {"type": "image", "data": "cG5n", "format": "png", "expected_tokens": 3}
    assert _chunk(chunk) == b"\x12\x0c\x0a\x03png\x12\x03png\x18\x03"
    with pytest.raises(ValueError, match="EncodedTextChunks"):
        ModelInput([EncodedTextChunk([1]), chunk]).to_ints()


def test_datum_keeps_images_with_zero_weight() -> None:
    model_input = ModelInput([EncodedTextChunk([1, 2]), ImageChunk(b"x", "png", 3), EncodedTextChunk([4, 5])])
    datum = datum_from_model_input_weights(model_input, [1.0] * 7)
    assert datum.model_input.chunks == [
        EncodedTextChunk([1, 2]),
        ImageChunk(b"x", "png", 3),
        EncodedTextChunk([4]),
    ]
    assert datum.loss_fn_inputs["target_tokens"].data == [2, 0, 0, 0, 4, 5]
    assert datum.loss_fn_inputs["weights"].data == [1.0, 0.0, 0.0, 0.0, 1.0, 1.0]


def test_datum_drops_an_image_cut_by_max_length() -> None:
    model_input = ModelInput([EncodedTextChunk([1, 2]), ImageChunk(b"x", "png", 3), EncodedTextChunk([4])])
    datum = datum_from_model_input_weights(model_input, [1.0] * 6, max_length=4)
    assert datum.model_input.chunks == [EncodedTextChunk([1])]
    assert datum.loss_fn_inputs["target_tokens"].data == [2]


def test_renderer_wraps_images_in_vision_tokens() -> None:
    renderer = Qwen3_5Renderer(SpecialTokenizer(), QWEN)
    image = "data:image/png;base64," + base64.b64encode(_png(256, 256)).decode()
    messages = [
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": "color?"}]},
        {"role": "assistant", "content": "red"},
    ]
    datum = conversation_to_datum(messages, renderer)
    chunks = datum.model_input.chunks
    (index,) = [i for i, chunk in enumerate(chunks) if isinstance(chunk, ImageChunk)]
    image, before, after = chunks[index], chunks[index - 1], chunks[index + 1]
    assert isinstance(image, ImageChunk)
    assert isinstance(before, EncodedTextChunk) and isinstance(after, EncodedTextChunk)
    assert image.expected_tokens == 64 and image.format == "jpeg"
    assert CharTokenizer().decode(before.tokens).endswith("<|vision_start|>")
    assert CharTokenizer().decode(after.tokens).startswith("<|vision_end|>color?")
    trained = [
        int(t)
        for t, w in zip(datum.loss_fn_inputs["target_tokens"].data, datum.loss_fn_inputs["weights"].data)
        if w
    ]
    assert CharTokenizer().decode(trained) == "\n</think>\n\nred<|im_end|>"


def test_renderer_without_image_processor_rejects_images() -> None:
    renderer = Qwen3_5Renderer(SpecialTokenizer())
    with pytest.raises(ValueError, match="image_processor"):
        renderer.build_generation_prompt([{"role": "user", "content": [{"type": "image", "image": "x"}]}])


def test_image_chunk_reads_file_and_data_uris(tmp_path: Path) -> None:
    path = tmp_path / "a photo.png"
    path.write_bytes(_png(256, 256))
    sources = [
        str(path),
        path.as_uri(),
        "data:image/png;base64," + base64.b64encode(_png(256, 256)).decode(),
        "data:image/png," + urllib.parse.quote(_png(256, 256)),
    ]
    for source in sources:
        assert QWEN.image_chunk(source).expected_tokens == 64


def test_image_chunk_applies_exif_orientation() -> None:
    exif = Image.Exif()
    exif[0x0112] = 6  # rotated 90 degrees clockwise
    buffer = io.BytesIO()
    Image.new("RGB", (512, 256), "red").save(buffer, format="JPEG", exif=exif)
    chunk = QWEN.image_chunk(Image.open(io.BytesIO(buffer.getvalue())))
    assert Image.open(io.BytesIO(chunk.data)).size == (256, 512)


def test_load_conversations_keeps_image_parts(tmp_path: Path) -> None:
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "red.png").write_bytes(_png(32, 32))
    rows = [
        [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "images/red.png"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.jpg"}},
                    {"type": "text", "text": "What color?"},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": "Red."}]},
        ],
        [
            {"role": "user", "content": [{"type": "image", "image": ""}]},
            {"role": "assistant", "content": "x"},
        ],
    ]
    path = tmp_path / "rows.jsonl"
    path.write_text("\n".join(json.dumps({"messages": messages}) for messages in rows))
    loaded, skipped = load_conversations(str(path))
    assert skipped == 1
    assert loaded[0]["messages"] == [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": str(tmp_path / "images" / "red.png")},
                {"type": "image", "image": "https://example.com/a.jpg"},
                {"type": "text", "text": "What color?"},
            ],
        },
        {"role": "assistant", "content": "Red."},
    ]
    renderer = Qwen3_5Renderer(SpecialTokenizer(), QWEN)
    user = loaded[0]["messages"][0]
    user["content"] = [user["content"][0], user["content"][2]]
    chunks = conversation_to_datum(loaded[0]["messages"], renderer).model_input.chunks
    assert [chunk.expected_tokens for chunk in chunks if isinstance(chunk, ImageChunk)] == [64]
