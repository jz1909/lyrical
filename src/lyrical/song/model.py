"""The song document: the one file every pipeline stage reads and writes."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel


class Char(BaseModel):
    """One display unit: a Han character, or a whole Latin word / number / punctuation mark."""

    c: str
    kind: Literal["han", "latin", "digit", "punct"]
    pinyin: str | None = None  # tone numbers, e.g. "wo3" 
    start: float | None = None  
    end: float | None = None
    confidence: float | None = None  


class Word(BaseModel):
    """A segmented word. `span` is [start, end) into the line's chars, like a Python slice."""

    span: tuple[int, int]
    text: str
    gloss: str | None = None  


class Line(BaseModel):
    text: str
    chars: list[Char]
    words: list[Word] = []
    translation: str | None = None  


class Audio(BaseModel):
    path: str  
    sha256: str
    duration_s: float
    sample_rate: int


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
