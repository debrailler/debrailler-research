"""Physical six-dot Braille CER; no translation or model dependency."""

from math import ceil, floor


def normalize(text: str) -> str:
    """Use the original word-gap and line-break rules for six-dot text."""
    if not isinstance(text, str) or any(
        not (0x2800 <= ord(ch) <= 0x283F or ch in " \t\r\n") for ch in text
    ):
        raise ValueError("expected six-dot Unicode Braille and whitespace")
    lines = (" ".join(line.replace("\u2800", " ").split()) for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def edits(ref: str, hyp: str) -> tuple[int, int, int]:
    """Return substitutions, deletions and insertions for a minimum edit path."""
    if ref == hyp:
        return (0, 0, 0)
    if not hyp:
        return (0, len(ref), 0)
    if not ref:
        return (0, 0, len(hyp))
    # Each entry carries distance and its S/D/I breakdown. Prefer the diagonal,
    # then deletion, then insertion on equal distances for stable diagnostics.
    prev = [(j, 0, 0, j) for j in range(len(hyp) + 1)]
    for i, a in enumerate(ref, start=1):
        cur = [(i, 0, i, 0)]
        for j, b in enumerate(hyp, start=1):
            c, s, d, k = prev[j - 1]
            if a == b:
                cur.append((c, s, d, k))
                continue
            dc, ds, dd, di = prev[j]
            ic, ins, ind, ini = cur[-1]
            cur.append(min(
                (c + 1, s + 1, d, k), (dc + 1, ds, dd + 1, di),
                (ic + 1, ins, ind, ini + 1), key=lambda item: item[0],
            ))
        prev = cur
    return prev[-1][1:]


def edit_distance(ref: str, hyp: str) -> int:
    """Return Levenshtein edit distance (substitutions + deletions + insertions)."""
    return sum(edits(ref, hyp))


def quantile(values: list[float], q: float) -> float | None:
    """Linear interpolation at (n - 1) q (Hyndman–Fan type 7)."""
    if not values:
        return None
    ordered = sorted(values)
    h = (len(ordered) - 1) * q
    lo = floor(h)
    return ordered[lo] + (ordered[ceil(h)] - ordered[lo]) * (h - lo)
