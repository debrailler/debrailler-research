"""Braille cell helpers.

A cell is a 6-bit int: dot k (1..6) is bit k-1, so ⠁ (dot 1) is 1 and ⠿ is 63.
That is also the Unicode Braille order: the character is chr(0x2800 + dots).

    1 ● ● 4
    2 ● ● 5
    3 ● ● 6
"""

BLANK = 0x2800

# Dot k's position relative to the cell centre, in units of the dot pitch.
DOT_OFFSETS = {1: (-0.5, -1.0), 2: (-0.5, 0.0), 3: (-0.5, 1.0),
               4: (0.5, -1.0), 5: (0.5, 0.0), 6: (0.5, 1.0)}


def to_char(dots: int) -> str:
    if not 0 <= dots < 64:
        raise ValueError(f"not a 6-dot cell: {dots}")
    return chr(BLANK + dots)


def from_char(ch: str) -> int:
    code = ord(ch) - BLANK
    if not 0 <= code < 64:
        raise ValueError(f"not a 6-dot Braille character: {ch!r}")
    return code


def is_cell_char(ch: str) -> bool:
    return 0 <= ord(ch) - BLANK < 64


def dot_list(dots: int) -> list[int]:
    return [k for k in range(1, 7) if dots >> (k - 1) & 1]


def from_dot_list(ks) -> int:
    return sum(1 << (k - 1) for k in ks)


def from_digits(s: str) -> int:
    """'146' -> cell with dots 1, 4, 6. '0' or '' -> empty cell."""
    return from_dot_list(int(c) for c in s if c != "0")


def to_digits(dots: int) -> str:
    return "".join(str(k) for k in dot_list(dots)) or "0"


def mirror(dots: int) -> int:
    """The cell seen from the other side of the paper: columns swap (1↔4, 2↔5, 3↔6)."""
    return (dots & 7) << 3 | dots >> 3


def rotate180(dots: int) -> int:
    """The cell turned upside down: 1↔6, 2↔5, 3↔4."""
    return from_dot_list(7 - k for k in dot_list(dots))
