"""The song document: the one file every pipeline stage reads and writes."""

from datetime import datetime
from typing import Any, Literal, Self

from pydantic import BaseModel, Field, model_validator


class Char(BaseModel):
    c: str = Field(min_length=1)
    kind: Literal["han", "latin", "digit", "punct"]
    pinyin: str | None = None  # tone numbers, e.g. "wo3"
    start: float | None = Field(default=None, ge=0)  # seconds
    end: float | None = Field(default=None, ge=0)
    confidence: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def check(self) -> Self:
        if self.kind == "han" and len(self.c) != 1:
            raise ValueError(f"a han char must be exactly one character, got {self.c!r}")
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError(f"{self.c!r}: start {self.start} is after end {self.end}")
        return self



class Line(BaseModel):
    text: str
    chars: list[Char] = Field(min_length=1)
    translation: str | None = None

    @model_validator(mode="after")
    def check(self) -> Self:
        joined = "".join(ch.c for ch in self.chars)
        if joined != "".join(self.text.split()):
            raise ValueError(f"chars {joined!r} don't match line text {self.text!r}")

        return self

    @property
    def start(self) -> float | None:
        return self.chars[0].start

    @property
    def end(self) -> float | None:
        return self.chars[-1].end


class Audio(BaseModel):
    path: str  # relative to the song.json folder
    sha256: str
    duration_s: float = Field(gt=0)
    sample_rate: int = Field(gt=0)


class StageRun(BaseModel):
    tool_version: str
    ran_at: datetime
    params: dict[str, Any] = {}


class Provenance(BaseModel):
    ingest: StageRun | None = None
    enrich: StageRun | None = None
    align: StageRun | None = None


class SongDocument(BaseModel):
    schema_version: Literal["1"] = "1"
    audio: Audio
    lines: list[Line]
    provenance: Provenance = Provenance()

    @model_validator(mode="after")
    def check_times_within_audio(self) -> Self:
        for line in self.lines:
            for ch in line.chars:
                for t in (ch.start, ch.end):
                    if t is not None and t > self.audio.duration_s:
                        raise ValueError(
                            f"{ch.c!r} has time {t}s, past the audio's end "
                            f"({self.audio.duration_s}s)"
                        )
        return self
