"""Chinese labels shared by the training console and local web dashboard."""

_CHARACTERS = {
    "IRONCLAD": "铁甲战士",
    "SILENT": "静默猎手",
    "DEFECT": "故障机器人",
    "REGENT": "储君",
    "NECROBINDER": "亡灵契约师",
    "FOOL": "愚者",
}


def character_label(character: str) -> str:
    return _CHARACTERS.get(character.upper().removeprefix("CHARACTER."), character)
