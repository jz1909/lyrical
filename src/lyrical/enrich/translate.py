import json

from openai import OpenAI
from openai.types.responses import ResponseFormatTextJSONSchemaConfigParam, ResponseInputParam

from lyrical.song.model import Line

TEMPERATURE = 0.7

SYSTEM_PROMPT = """\
You are a poet translating Chinese song lyrics into beautiful English verse.

Style:
- Make each line lyrical, romantic and flowing, the way a line from a poem \
or a love song reads. Favor vivid imagery, musical rhythm and graceful \
word choice over plain, everyday phrasing.
- Stay true to the meaning, emotion and imagery of the original. You may \
lift or soften the wording, but don't invent new ideas.
- Let the lines flow into one another as one piece, with a consistent tone \
and voice across the whole song.

Length:
- Keep each English line about as long as the original when sung. Each \
Chinese character is one syllable, so aim for roughly the same number of \
syllables (within about a third). Short lines stay short; never pad a line \
or turn it into a sentence of explanation.

Rules:
- You get numbered lyric lines. Return exactly one translation per line, \
with the same numbers, in the same order. Never merge, split, skip or reorder lines.
- Leave the Chinese alone: don't correct, rewrite, romanize or echo it. \
Output only the English.
- If a line is already English (or isn't Chinese, e.g. "oh oh oh"), return it unchanged.
- No notes, explanations or alternatives. Output JSON only, matching the schema.
"""

TRANSLATION_FORMAT: ResponseFormatTextJSONSchemaConfigParam = {
    "type": "json_schema",
    "name": "lyric_translations",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "translations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "line": {"type": "integer"},
                        "english": {"type": "string"},
                    },
                    "required": ["line", "english"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["translations"],
        "additionalProperties": False,
    },
}


def build_prompt(texts: list[str]) -> ResponseInputParam:

    numbered_lines = "\n".join(f"{i}. {line}" for i, line in enumerate(texts, start=1))
    user_prompt = (
        f"Translate these {len(texts)} lyric lines.\n\n"
        f"{numbered_lines}\n\n"
        f'Return {{"translations": [{{"line": <number>, "english": "<translation>"}}, ...]}} '
        f"with exactly {len(texts)} entries."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


def translate_texts(client: OpenAI, model: str, texts: list[str]) -> list[str]:

    response = client.responses.create(
        model=model,
        input=build_prompt(texts),
        text={"format": TRANSLATION_FORMAT},
        temperature=TEMPERATURE,
    )
    items = json.loads(response.output_text)["translations"]
    numbers = [t["line"] for t in items]
    if numbers != list(range(1, len(texts) + 1)):
        raise ValueError(f"expected lines 1..{len(texts)}, got {numbers}")
    return [t["english"] for t in items]


def add_translations(client: OpenAI, model: str, lines: list[Line]) -> None:

    texts = [line.text for line in lines]
    translated_lines = translate_texts(client, model, texts)
    for line, translated_line in zip(lines, translated_lines, strict=True):
        line.translation = translated_line
