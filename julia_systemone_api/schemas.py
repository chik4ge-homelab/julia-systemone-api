from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, StrictStr, model_validator


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: StrictStr
    instructions: StrictStr
    criteria: Any = None

    @model_validator(mode="after")
    def validate_question(self) -> Question:
        if not self.instructions.strip():
            raise ValueError("instructions must be a nonempty string")

        if self.type == "choice":
            if not isinstance(self.criteria, dict):
                raise ValueError("choice criteria must map IDs to descriptions")
            _validate_options(self.criteria)
            if any(not isinstance(key, str) or not key.strip() for key in self.criteria):
                raise ValueError("choice criteria IDs must be nonempty strings")
        elif self.type == "score":
            if not isinstance(self.criteria, list):
                raise ValueError("score criteria must be an ordered list")
            _validate_options(self.criteria)
        elif self.type == "noul":
            if self.criteria is not None:
                if not isinstance(self.criteria, dict) or set(self.criteria) != {"false", "true"}:
                    raise ValueError("noul criteria must contain exactly false and true")
                if any(not isinstance(item, str) or not item.strip() for item in self.criteria.values()):
                    raise ValueError("noul criteria descriptions must be nonempty strings")
        else:
            raise ValueError("type must be choice, score, or noul")
        return self


def _validate_options(options: dict[Any, Any] | list[Any]) -> None:
    if not 2 <= len(options) <= 20:
        raise ValueError("criteria must contain 2 to 20 options")
    values = options.values() if isinstance(options, dict) else options
    if any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError("criteria descriptions must be nonempty strings")


class SystemOneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: StrictStr
    state: str | dict[str, Any] | list[Any]
    questions: dict[StrictStr, Question]

    @model_validator(mode="after")
    def validate_request(self) -> SystemOneRequest:
        if isinstance(self.state, str):
            if not self.state.strip():
                raise ValueError("state must not be empty")
        elif not self.state:
            raise ValueError("state must not be empty")
        if not self.questions:
            raise ValueError("questions must contain at least one question")
        if any(not question_id.strip() for question_id in self.questions):
            raise ValueError("question IDs must be nonempty strings")
        return self
