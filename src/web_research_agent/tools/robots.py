"""Conservative robots evaluation for the narrow direct URL grammar."""

import re
from fnmatch import fnmatchcase
from urllib.parse import quote

from web_research_agent.tools.direct import AGENT


def _normalize(rule: str) -> str:
    def decode(matched: re.Match[str]) -> str:
        octet = int(matched[1], 16)
        char = chr(octet)
        return char if re.fullmatch(r"[A-Za-z0-9._~-]", char) else f"%{octet:02X}"

    escaped = quote(rule, safe="/%*?$[]!")
    if re.search(r"%(?![0-9a-fA-F]{2})", escaped):
        raise ValueError("Malformed robots rule")
    return re.sub(r"%([0-9a-fA-F]{2})", decode, escaped)


def parse_robots(text: str) -> tuple[tuple[str, bool], ...]:
    groups: list[tuple[list[str], list[tuple[str, bool]]]] = []
    agents: list[str] = []
    rules: list[tuple[str, bool]] = []
    started_rules = False
    if len(text.splitlines()) > 4096:
        raise ValueError("Robots record limit exceeded")
    for raw in text.lstrip("\ufeff").splitlines():
        if len(raw) > 2048 or "\0" in raw:
            raise ValueError("Invalid robots record")
        line = raw.split("#", 1)[0].strip()
        key, separator, value = line.partition(":")
        key, value = key.strip().lower(), value.strip()
        if not separator:
            if key.startswith(("user-agent", "disallow", "allow")):
                raise ValueError("Malformed robots record")
            continue
        if key == "user-agent":
            if started_rules:
                groups.append((agents, rules))
                agents, rules, started_rules = [], [], False
            if not re.fullmatch(r"[A-Za-z_-]+|\*", value):
                raise ValueError("Malformed robots user agent")
            agents.append(value.lower())
        elif key in {"allow", "disallow"} and agents:
            started_rules = True
            if value:
                if not value.startswith("/") or value.count("*") > 16:
                    raise ValueError("Unsupported robots rule")
                rules.append((_normalize(value), key == "allow"))
    groups.append((agents, rules))
    specific = [rules for agents, rules in groups if AGENT in agents]
    selected = specific or [rules for agents, rules in groups if "*" in agents]
    return tuple(rule for group in selected for rule in group)


def allows(path: str, rules: tuple[tuple[str, bool], ...]) -> bool:
    matches = []
    for rule, permission in rules:
        anchored = rule.endswith("$")
        pattern = rule.removesuffix("$") if anchored else rule
        pattern = "".join(f"[{char}]" if char in "?[]" else char for char in pattern)
        if fnmatchcase(path, pattern if anchored else pattern + "*"):
            matches.append((len(rule.encode()), permission))
    return max(matches, default=(0, True))[1]
