from minisweagent.config import get_config_from_spec
from minisweagent.utils.serialize import recursive_merge


def test_terminal_config_only_changes_settings_of_mini():
    mini, terminal = get_config_from_spec("mini"), get_config_from_spec("terminal")
    merged = recursive_merge(mini, terminal)
    assert {k: v for k, v in merged["agent"].items() if k.endswith("_template")} == {
        k: v for k, v in mini["agent"].items() if k.endswith("_template")
    }
    assert {k: v for k, v in merged["model"].items() if k.endswith("_template")} == {
        k: v for k, v in mini["model"].items() if k.endswith("_template")
    }
    assert merged["environment"] == mini["environment"] | {"timeout": 120}
    assert merged["model"]["model_kwargs"]["drop_params"] is True
    assert merged["agent"]["step_limit"] == 250 and merged["agent"]["max_consecutive_format_errors"] == 0
