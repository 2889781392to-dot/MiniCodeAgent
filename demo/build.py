"""Build a portable case gallery from three reviewed projections. No session input."""
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PACKAGE = HERE.parent / "src" / "minicodeagent"
# Hash the reviewed UTF-8 text with LF line endings on every platform.
CASES = (
    ("pig-latin", PACKAGE / "trace-demo.json", "d8403b19dec3eecf98a8b94faf46cf2db74cc25ade924e372cbacf321cd98e08"),
    ("dominoes", HERE / "dominoes.json", "8cdb917a168cd30a1ffbf855f54783520278d080685a3200cfc9f63fb5fb8c52"),
    ("go-counting", HERE / "go-counting.json", "4cbab57a16f25f124433895ec889ae05eb4af817560c029c95474bf32d9dd96f"),
)


def reviewed_case(slug, path, digest):
    text = path.read_text(encoding="utf-8")
    if sha256(text.encode()).hexdigest() != digest:
        raise ValueError(f"Review the public projection before publishing {slug}")
    return dict(json.loads(text), slug=slug)


def build():
    cases = [reviewed_case(*case) for case in CASES]
    encoded = json.dumps({"cases": cases}, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    page = (PACKAGE / "trace.html").read_text(encoding="utf-8")
    style = (HERE / "gallery.css").read_text(encoding="utf-8")
    shell = (HERE / "gallery.html").read_text(encoding="utf-8")
    script = (HERE / "gallery.js").read_text(encoding="utf-8")
    start = page.index("<header>")
    page = page[:start] + shell + page[page.index("<main>", start):]
    page = page.replace('<html lang="en">', '<html lang="zh-CN">')
    page = page.replace("</style>", style + "\n</style>", 1)
    page = page.replace("</body>", f"<script>\n{script}\n</script>\n</body>")
    if page.count("{{TRACE_DATA}}") != 1:
        raise ValueError("Missing or ambiguous trace payload")
    return page.replace("{{TRACE_DATA}}", encoded)


if __name__ == "__main__":
    target = HERE / "_site"
    target.mkdir(exist_ok=True)
    (target / "index.html").write_text(build(), encoding="utf-8", newline="\n")
    print("Open demo/_site/index.html")
