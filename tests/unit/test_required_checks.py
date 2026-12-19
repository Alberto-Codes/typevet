"""Main protection requires both Actions checks for every pull request."""

from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.unit

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"


@pytest.mark.parametrize(
    ("workflow", "context"),
    [("ci.yml", "gates"), ("codeql.yml", "analyze")],
)
def test_required_check_runs_on_every_main_pr(workflow: str, context: str) -> None:
    """A path filter would leave the required check pending on a docs-only PR."""
    path = WORKFLOWS / workflow
    assert path.is_file(), f"Missing workflow for required check {context}"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["on"]["pull_request"] == {"branches": ["main"]}
    job = config["jobs"][context]
    assert job.get("name", context) == context
    assert "if" not in job
    assert "needs" not in job
    assert job.get("continue-on-error", False) is False
