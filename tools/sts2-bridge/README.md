# `tools/sts2-bridge`

Lightweight C# bridge for **Slay the Spire 2 (`v0.115.0`)** with zero Protobuf and zero NuGet dependencies:

- **`GodotStubs`**: Minimal Godot 4.5 shims (`GodotSharp.dll`) for headless `sts2.dll` loading.
- **`Sts2Bridge.Core`**: Shared static catalog exporter, canonical public state JSON exporter, and action executor.
- **`Sts2Bridge.Headless`**: Animation-free headless runner (`InlineSynchronizationContext` + Harmony presentation skippers) for `--static-catalog` and JSONL same-seed parity.
- **`Sts2Bridge.LiveMod`**: Thin Steam live-play mod connecting real game runs (including mid-run saves) to `autospire play` (`http://127.0.0.1:8765`) for human expert spectating.

## Quick Start

```bash
tools/sts2-bridge/setup.sh
dotnet build -c Release tools/sts2-bridge/Sts2Bridge.sln
dotnet tools/sts2-bridge/src/Sts2Bridge.Headless/bin/Release/net9.0/Sts2Bridge.Headless.dll --static-catalog
```

## Live Spectating

```bash
uv run autospire play <experiment> --storage s3://autospire --port 8765
# Open http://127.0.0.1:8765/ in a browser for Top-K probabilities, Pause, and Single-Step control.
```

### Live Contract & Phase Coverage

- **Sampling-only inference**: `autospire play` loads only the sampling policy (`SamplingPolicy`) without privileged Critic inputs; the spectator UI displays `—` when Critic value is unavailable.
- **Game-thread scheduling & single-step protocol**: `Sts2Bridge.LiveMod` binds to interactive game-thread events and enforces a single-use step permit token (verifying run/frame/candidate identity after HTTP round-trip; failed executions return the token).
- **Supported vs. paused phases**: Actionable candidates are exported for `combat`, `event`, and `map` phases. Unsupported phases (`rewards`, `shop`, `rest_site`, `treasure`, `card_select`) and transient states (`room_transition`, `action_executing`, `enemy_turn`, `combat_ending`) explicitly pause with a `pause_reason` rather than emitting invalid map moves. Crystal Sphere UI board export (to feed `autospire.engine.native.crystal_sphere_pick`) is deferred to a later Bridge phase.
