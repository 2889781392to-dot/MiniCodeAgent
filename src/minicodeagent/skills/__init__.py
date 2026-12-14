"""Operator-selected skills bundled with this version of MiniCodeAgent."""

from importlib.resources import files


BUILTIN_SKILLS = ("verify-public-contract",)


def with_skill(prompt: str, name: str | None) -> str:
    if name is None:
        return prompt
    if name not in BUILTIN_SKILLS:
        raise ValueError(f"Unknown built-in skill: {name}")
    resource = files(__package__).joinpath(name, "SKILL.md")
    text = resource.read_text(encoding="utf-8")
    _, separator, instructions = text.partition("\n---\n")
    if not separator or not instructions.strip():
        raise ValueError(f"Invalid built-in skill: {name}")
    return f"{prompt}\n\n{instructions.strip()}"
