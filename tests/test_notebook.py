import json
import re
from pathlib import Path

import pytest

from vogan.cli import main


def test_notebook_only_calls_real_commands() -> None:
    cells = json.loads(Path("notebooks/run_colab.ipynb").read_text())["cells"]
    code = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    used = set(re.findall(r"python -m vogan\.cli (?:--\S+ \S+ )*([a-z-]+)", code))
    assert {"check", "prepare-data", "build-cache", "train", "evaluate", "compare", "demo"} <= used
    for command in used:
        with pytest.raises(SystemExit) as exit_info:
            main([command, "--help"])
        assert exit_info.value.code == 0
    assert "ghp_" not in code and "github_pat_" not in code
