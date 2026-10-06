"""Bounded real-engine probe. Raw evidence is local, never a model observation."""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", default="autospire-probe-01")
    args = parser.parse_args()
    engine = args.engine.resolve()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    messages: queue.Queue[str | None] = queue.Queue()
    env = dict(os.environ, DOTNET_ROLL_FORWARD="LatestPatch")
    with args.output.with_suffix(".stderr.log").open("w") as err:
        proc = subprocess.Popen(
            [
                os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                str(engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll"),
            ],
            cwd=engine,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
        )

        def read() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                messages.put(line)
            messages.put(None)

        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        with args.output.open("w") as output:

            def receive() -> dict:
                deadline = time.monotonic() + 30
                while True:
                    try:
                        line = messages.get(timeout=max(0, deadline - time.monotonic()))
                    except queue.Empty:
                        raise TimeoutError("Engine response exceeded 30 seconds") from None
                    if line is None:
                        raise RuntimeError(f"Engine exited: {proc.poll()}")
                    if line.startswith("{"):
                        response = json.loads(line)
                        output.write(json.dumps({"response": response}) + "\n")
                        output.flush()
                        if response.get("type") == "error":
                            raise RuntimeError(response.get("message"))
                        return response

            def send(command: dict) -> dict:
                assert proc.stdin is not None
                output.write(json.dumps({"command": command}) + "\n")
                proc.stdin.write(json.dumps(command) + "\n")
                proc.stdin.flush()
                return receive()

            try:
                if receive().get("type") != "ready":
                    raise RuntimeError("Missing engine ready handshake")
                state = send(
                    {"cmd": "start_run", "character": "Ironclad", "seed": args.seed, "ascension": 0}
                )
                for _ in range(20):
                    decision = state.get("decision")
                    print(json.dumps(state, ensure_ascii=False))
                    if decision == "combat_play":
                        card = next(
                            c
                            for c in state["hand"]
                            if c["can_play"] and c["target_type"] == "AnyEnemy"
                        )
                        action = {
                            "cmd": "action",
                            "action": "play_card",
                            "args": {
                                "card_index": card["index"],
                                "target_index": state["enemies"][0]["index"],
                            },
                        }
                        after = send(action)
                        print(
                            json.dumps(
                                {"selected_action": action, "after": after}, ensure_ascii=False
                            )
                        )
                        return
                    if decision == "event_choice":
                        action = {
                            "cmd": "action",
                            "action": "choose_option",
                            "args": {"option_index": 0},
                        }
                    elif decision == "map_select":
                        node = state["choices"][0]
                        action = {
                            "cmd": "action",
                            "action": "select_map_node",
                            "args": {"col": node["col"], "row": node["row"]},
                        }
                    else:
                        raise RuntimeError(f"Probe route needs explicit handling: {decision}")
                    state = send(action)
                raise RuntimeError("Probe exceeded 20 navigation decisions")
            finally:
                if proc.stdin:
                    proc.stdin.close()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                thread.join(timeout=1)
                if proc.stdout:
                    proc.stdout.close()


if __name__ == "__main__":
    main()
