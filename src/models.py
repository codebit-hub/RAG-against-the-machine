"""
Pydantic data models for the entire pipeline.
"""

import uuid
from pydantic import BaseModel, Field


class UnansweredQuestion(BaseModel):
    """A query to be searched and answered."""

    # Creates unique ID, e.g. '3c6c9a3d-e18d-4c83-beb3-93d4ad4474f8'
    question_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    question: str


class MinimalSource(BaseModel):
    """Represents a single retrieved chunk of text."""

    file_path: str
    first_character_index: int
    last_character_index: int


class AnsweredQuestion(UnansweredQuestion):
    """A searched question with ground-truth sources and answer."""

    sources: list[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Input dataset containing multiple questions."""

    rag_questions: list[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """Search results for a single query."""

    question_id: str
    question: str
    retrieved_sources: list[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """Generated answer and sources for a single query."""

    answer: str


class StudentSearchResults(BaseModel):
    """Final output JSON structure for the search command."""

    search_results: list[MinimalSearchResults]
    k: int


class StudentSearchResultsAndAnswer(BaseModel):
    """Final output JSON structure for the answer command."""

    search_results: list[MinimalAnswer]
    k: int
