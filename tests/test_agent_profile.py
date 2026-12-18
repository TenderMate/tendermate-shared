"""AgentProfile: the json_output flag (JSON mode) is config, not a sampling kwarg."""

from __future__ import annotations

import json
from pathlib import Path

from tendermate_shared.agents import AgentProfile, load_agent_profiles


def test_json_output_defaults_false_and_is_not_a_sampling_kwarg() -> None:
    assert AgentProfile(model="m").json_output is False

    profile = AgentProfile(model="m", temperature=0.0, json_output=True)

    assert profile.sampling_kwargs() == {"temperature": 0.0}


def test_json_output_loads_from_profile_json(tmp_path: Path) -> None:
    (tmp_path / "specs.json").write_text(
        json.dumps({"provider": "deepseek", "model": "deepseek-flash", "json_output": True}),
        encoding="utf-8",
    )
    (tmp_path / "tools.json").write_text(json.dumps({"model": "deepseek-v4-pro"}), encoding="utf-8")

    profiles = load_agent_profiles(tmp_path)

    assert profiles["specs"].json_output is True
    assert profiles["tools"].json_output is False
