"""Remove superseded source paths while preserving native restore transitions."""

from typing import Any


def retained_positions(instructions: list[dict[str, Any]]) -> list[int]:
    retained: list[int] = []
    bookmarks: dict[str, int] = {}
    for index, instruction in enumerate(instructions):
        if instruction['op'] == 'capture':
            bookmarks[instruction['name']] = len(retained)
        elif instruction['op'] == 'restore':
            position = bookmarks[instruction['name']]
            del retained[position + 1:]
            bookmarks = {name: offset for name, offset in bookmarks.items() if offset <= position}
        retained.append(index)
    return retained
