"""Markdown helpers shared by the report writers."""


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head), *("| " + " | ".join(map(str, r)) + " |" for r in rows)])


def pct(x, n=1):
    return "–" if x is None else f"{100 * x:.{n}f}%"
