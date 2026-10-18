"""Native operation choices remain owned until valid input completes their effects."""

import json
import os
import queue
import subprocess
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        not os.environ.get("AUTOSPIRE_ENGINE"), reason="local engine not configured"
    ),
]


@pytest.fixture
def native_protocol() -> Iterator[Callable[[dict[str, object]], dict[str, object]]]:
    """Send JSON at the public native protocol boundary, including rejected inputs."""
    engine = Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()
    process = subprocess.Popen(
        [
            os.environ["AUTOSPIRE_DOTNET"],
            str(engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"),
        ],
        cwd=engine,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert process.stdin is not None and process.stdout is not None
    messages: queue.Queue[str] = queue.Queue()

    def drain() -> None:
        assert process.stdout is not None
        for line in process.stdout:
            if line.startswith("{"):
                messages.put(line)

    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    def receive() -> dict[str, object]:
        response = json.loads(messages.get(timeout=30))
        assert isinstance(response, dict)
        return response

    def request(command: dict[str, object]) -> dict[str, object]:
        assert process.stdin is not None
        process.stdin.write(json.dumps(command) + "\n")
        process.stdin.flush()
        return receive()

    try:
        assert receive()["type"] == "ready"
        yield request
    finally:
        process.terminate()
        process.wait(timeout=5)
        reader.join(timeout=5)


def cards(response: dict[str, object]) -> list[dict[str, object]]:
    return observation_entries(response, "cards")


def observation_entries(response: dict[str, object], key: str) -> list[dict[str, object]]:
    observation = response["autospire"]
    assert isinstance(observation, dict)
    entries = observation[key]
    assert isinstance(entries, list)
    assert all(isinstance(entry, dict) for entry in entries)
    return entries


def survivor_selection(
    request: Callable[[dict[str, object]], dict[str, object]],
) -> dict[str, object]:
    request(
        {
            "cmd": "start_run",
            "character": "Silent",
            "seed": "operation-invalid",
            "replay_evidence": True,
        }
    )
    request(
        {
            "cmd": "set_player",
            "hp": 1000,
            "max_hp": 1000,
            "deck": ["SURVIVOR", "STRIKE_SILENT", "DEFEND_SILENT", "INJURY", "INJURY"],
        }
    )
    state = request(
        {
            "cmd": "enter_room",
            "type": "combat",
            "encounter": "FUZZY_WURM_CRAWLER_WEAK",
        }
    )
    survivor = next(
        card for card in cards(state) if card["zone"] == "hand" and card["kind"] == "CARD.SURVIVOR"
    )
    state = request(
        {"cmd": "action", "action": "play_card", "args": {"card_index": survivor["index"]}}
    )
    assert state["decision"] == "card_select"
    return state


@pytest.mark.parametrize("indices", ["0,0", "-1", "0,99", "", "invalid"])
def test_invalid_combat_selection_preserves_the_pending_choice(
    native_protocol: Callable[[dict[str, object]], dict[str, object]],
    indices: str,
) -> None:
    request = native_protocol
    state = survivor_selection(request)
    before = [card["ref"] for card in cards(state) if card["zone"] == "hand"]
    rejected = request({"cmd": "action", "action": "select_cards", "args": {"indices": indices}})
    assert rejected["type"] == "error" and rejected["message"] == "Invalid selection indices"
    state = request({"cmd": "action", "action": "end_turn", "args": {}})
    assert state["decision"] == "card_select"
    assert [card["ref"] for card in cards(state) if card["zone"] == "hand"] == before
    state = request({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
    assert state["decision"] == "combat_play"
    assert not any(card["zone"] == "play" for card in cards(state))


def test_incompatible_action_cannot_execute_during_pending_combat_selection(
    native_protocol: Callable[[dict[str, object]], dict[str, object]],
) -> None:
    request = native_protocol
    state = survivor_selection(request)
    strike = next(
        card
        for card in cards(state)
        if card["kind"] == "CARD.STRIKE_SILENT" and card["zone"] == "hand"
    )
    rejected = request(
        {
            "cmd": "action",
            "action": "play_card",
            "args": {"card_index": strike["index"], "target_index": 0},
        }
    )
    assert rejected["type"] == "error"
    assert rejected["message"] == "Resolve the pending selection before submitting another action"
    state = request({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
    assert state["decision"] == "combat_play"


def test_published_native_choice_has_its_source_metadata(
    native_protocol: Callable[[dict[str, object]], dict[str, object]],
) -> None:
    state = survivor_selection(native_protocol)
    evidence = state["replay_evidence"]
    assert isinstance(evidence, dict)
    cause = evidence["pending_selection_cause"]
    assert isinstance(cause, dict)
    assert cause["source_kind"] == "CARD.SURVIVOR"
    assert cause["operation"] == "from_hand_for_discard"
    assert set(cause["candidate_refs"]) == {
        card["ref"] for card in cards(state) if card["zone"] == "hand"
    }


def test_shop_removal_resumes_once_and_rejects_a_second_purchase(
    native_protocol: Callable[[dict[str, object]], dict[str, object]],
) -> None:
    request = native_protocol
    request({"cmd": "start_run", "character": "Ironclad", "seed": "operation-shop"})
    request({"cmd": "set_player", "gold": 1000})
    state = request({"cmd": "enter_room", "type": "shop"})
    price = next(
        choice["price"]
        for choice in observation_entries(state, "choices")
        if choice["kind"] == "remove_card"
    )
    assert isinstance(price, int)
    before = {card["ref"] for card in cards(state) if card["zone"] == "deck"}
    state = request({"cmd": "action", "action": "remove_card", "args": {}})
    assert state["decision"] == "card_select"
    state = request({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
    assert state["decision"] == "shop"
    assert len(before - {card["ref"] for card in cards(state) if card["zone"] == "deck"}) == 1
    player = state["player"]
    assert isinstance(player, dict)
    assert player["gold"] == 1000 - price
    rejected = request({"cmd": "action", "action": "remove_card", "args": {}})
    assert rejected["type"] == "error" and rejected["message"] == "Unavailable shop entry"


@pytest.fixture(scope="module")
def operations_checks(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    engine = Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()
    root = Path(__file__).parents[3]
    output = tmp_path_factory.mktemp("operation-checks")
    build = subprocess.run(
        [
            "dotnet",
            "build",
            str(root / "vendor/sts2-cli/tests/Operations.Checks/Operations.Checks.csproj"),
            f"-p:EngineDirectory={engine}",
            "-o",
            str(output),
            "--nologo",
            "-v:q",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    return engine, output / "Operations.Checks.dll"


@pytest.mark.parametrize("scenario", ["selection_failure", "selection_canceled", "selection_hang"])
def test_native_continuation_failure_or_stall_cannot_publish_a_stable_decision(
    operations_checks: tuple[Path, Path],
    scenario: str,
) -> None:
    engine, checks = operations_checks
    result = subprocess.run(
        [os.environ["AUTOSPIRE_DOTNET"], str(checks), str(engine), scenario],
        cwd=engine,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert data["result"]["type"] == "error" and data["lifetime_rejected"] is True
