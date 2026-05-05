from __future__ import annotations

DEFAULT_CLASSES = [
    "background",
    "impervious_surface",
    "building",
    "bare_earth",
    "vegetation",
    "water",
]

CLASS_TO_ID = {name: idx for idx, name in enumerate(DEFAULT_CLASSES)}

DEFAULT_PALETTE = {
    0: (0, 0, 0),
    1: (180, 180, 180),
    2: (220, 20, 60),
    3: (210, 160, 90),
    4: (34, 139, 34),
    5: (30, 144, 255),
}


def class_name(index: int, classes: list[str] | None = None) -> str:
    names = classes or DEFAULT_CLASSES
    if 0 <= index < len(names):
        return names[index]
    return f"class_{index}"
