"""The public gallery is built from reviewed files, never from a session directory."""
import json
from pathlib import Path
import re
import runpy

import pytest

gallery = runpy.run_path(str(Path(__file__).resolve().parents[1] / "demo" / "build.py"))


def test_gallery_links_and_recorded_outcomes():
    page = gallery["build"]()
    cases = json.loads(page.split('<script id="trace" type="application/json">')[1].split("</script>")[0])["cases"]
    assert re.findall('href="#([^"]+)"', page) == [c["slug"] for c in cases]
    assert [(c["slug"], len(c["rows"]), c["verifier"]) for c in cases] == [
        ("pig-latin", 98, "Passed"), ("dominoes", 99, "Failed"), ("go-counting", 93, "Failed"),
    ]
    for case in cases:
        assert case["rows"][case["focus"] - 1]["note"]
        assert case["rows"][-1]["status"] == case["status"]
        assert all(i == r["seq"] for i, r in enumerate(case["rows"], start=1))
    assert cases[1]["rows"][81]["facts"]["Estimated savings"] == 1444
    assert cases[2]["rows"][83]["facts"]["Exit code"] == 0
    assert "default-src 'none'" in page
    assert not re.search(r"<(?:script|img|iframe)\b[^>]*\bsrc=", page, re.I)
    assert "{{TRACE_DATA}}" not in page


def test_gallery_rejects_unreviewed_content(tmp_path):
    _, _, digest = gallery["CASES"][0]
    other = tmp_path / "session.json"
    other.write_text('{"private": true}', encoding="utf-8")
    with pytest.raises(ValueError, match="Review"):
        gallery["reviewed_case"]("pig-latin", other, digest)
