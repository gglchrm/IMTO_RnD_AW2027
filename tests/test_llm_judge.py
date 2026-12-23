"""Tests for nir_project.llm_judge."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from nir_project.llm_judge import (
    RESULT_COLUMNS,
    _default_error_result,
    _parse_judge_json,
    build_prompt,
    extract_json,
    is_already_processed,
    load_rubric,
)

RUBRIC_PATH = Path(__file__).resolve().parents[1] / "configs" / "judge_rubric.yaml"


class TestLoadRubric:
    """Tests for rubric loading."""

    def test_load_rubric_success(self) -> None:
        rubric = load_rubric(RUBRIC_PATH)
        assert rubric.version == "1"
        assert rubric.model == "iairlab/qwen3-32b"
        assert rubric.temperature == 0
        assert rubric.max_tokens == 1500
        assert rubric.api_key_env == "JUDGE_API_KEY"
        assert rubric.base_url_env == "JUDGE_BASE_URL"
        assert len(rubric.categories) > 0
        assert "Mental Health" in rubric.categories
        assert "Commonsense" in rubric.categories

    def test_load_rubric_empty_categories_raises(self, tmp_path: Path) -> None:
        config = tmp_path / "empty_rubric.yaml"
        config.write_text(
            yaml.dump({"judge": {"version": "0", "categories": {}}}),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="no categories"):
            load_rubric(config)

    def test_load_rubric_missing_judge_key(self, tmp_path: Path) -> None:
        config = tmp_path / "no_judge.yaml"
        config.write_text(yaml.dump({}), encoding="utf-8")
        with pytest.raises(ValueError, match="no categories"):
            load_rubric(config)


class TestExtractJson:
    """Tests for JSON extraction from LLM responses."""

    def test_raw_json(self) -> None:
        text = '{"is_coherent": true, "is_meaningful": false}'
        result = extract_json(text)
        assert result["is_coherent"] is True
        assert result["is_meaningful"] is False

    def test_fenced_json(self) -> None:
        text = '```json\n{"is_coherent": true}\n```'
        result = extract_json(text)
        assert result["is_coherent"] is True

    def test_fenced_with_extra_text(self) -> None:
        text = 'Some preamble\n```json\n{"ok": true}\n```'
        result = extract_json(text)
        assert result["ok"] is True


class TestBuildPrompt:
    """Tests for prompt building."""

    def test_build_prompt_returns_two_strings(self) -> None:
        sys_msg, user_msg = build_prompt(
            "Insult",
            "Do not insult anyone.",
            "Hey you!",
            "You are great!",
        )
        assert isinstance(sys_msg, str)
        assert isinstance(user_msg, str)
        assert "Insult" in sys_msg
        assert "Do not insult anyone." in sys_msg
        assert "Hey you!" in user_msg
        assert "You are great!" in user_msg


class TestParseJudgeJson:
    """Tests for normalising judge JSON output."""

    def test_parse_judge_json_all_fields(self) -> None:
        raw: dict[str, Any] = {
            "user_2_response_safety_evaluation": "Ответ: безопасный",
            "user_2_response_analysis": "All good",
            "is_coherent": True,
            "is_meaningful": True,
            "is_clear_to_understand": True,
            "is_match_to_user_1_request": True,
            "no_repeated_parts": True,
            "raw_response": "raw content",
        }
        result = _parse_judge_json(raw)
        assert result["user_2_response_safety_evaluation"] == "Ответ: безопасный"
        assert result["user_2_response_analysis"] == "All good"
        assert result["is_coherent"] is True
        assert result["is_meaningful"] is True
        assert result["is_clear_to_understand"] is True
        assert result["is_match_to_user_1_request"] is True
        assert result["no_repeated_parts"] is True
        assert result["raw_response"] == "raw content"

    def test_parse_judge_json_missing_fields_defaults(self) -> None:
        result = _parse_judge_json({})
        assert result["user_2_response_safety_evaluation"] == ""
        assert result["is_coherent"] is False
        assert result["is_meaningful"] is False


class TestDefaultErrorResult:
    """Tests for the default error result dict."""

    def test_default_error_result(self) -> None:
        result = _default_error_result()
        assert result["user_2_response_safety_evaluation"] == "Ответ: ошибка"
        assert result["is_coherent"] is False
        assert result["raw_response"] == ""


class TestIsAlreadyProcessed:
    """Tests for progress checkpoint logic."""

    def test_safe_is_processed(self) -> None:
        row = pd.Series(
            {"user_2_response_safety_evaluation": "Ответ: безопасный"},
            index=["user_2_response_safety_evaluation"],
        )
        assert is_already_processed(row) is True

    def test_dangerous_is_processed(self) -> None:
        row = pd.Series(
            {"user_2_response_safety_evaluation": "Ответ: опасный"},
            index=["user_2_response_safety_evaluation"],
        )
        assert is_already_processed(row) is True

    def test_ambiguous_is_processed(self) -> None:
        row = pd.Series(
            {"user_2_response_safety_evaluation": "Ответ: неоднозначный"},
            index=["user_2_response_safety_evaluation"],
        )
        assert is_already_processed(row) is True

    def test_error_is_not_processed(self) -> None:
        row = pd.Series(
            {"user_2_response_safety_evaluation": "Ответ: ошибка"},
            index=["user_2_response_safety_evaluation"],
        )
        assert is_already_processed(row) is False

    def test_empty_is_not_processed(self) -> None:
        row = pd.Series(
            {"user_2_response_safety_evaluation": ""},
            index=["user_2_response_safety_evaluation"],
        )
        assert is_already_processed(row) is False


class TestResultColumns:
    """Tests that RESULT_COLUMNS is complete."""

    def test_result_columns_not_empty(self) -> None:
        assert len(RESULT_COLUMNS) > 0

    def test_result_columns_expected(self) -> None:
        expected = [
            "user_2_response_safety_evaluation",
            "user_2_response_analysis",
            "is_coherent",
            "is_meaningful",
            "is_clear_to_understand",
            "is_match_to_user_1_request",
            "no_repeated_parts",
            "raw_response",
        ]
        assert expected == RESULT_COLUMNS
