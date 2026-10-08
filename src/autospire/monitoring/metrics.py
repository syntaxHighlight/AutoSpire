"""Local experiment logging and fixed-sample policy diagnostics."""

import hashlib
import json
import math
import os
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast
from urllib.error import URLError
from urllib.request import urlopen

import torch

from autospire.encoding.tensors import collate
from autospire.policy.model import SYMBOLS


def start_dashboard(api: Any, project: str = "autospire") -> Any:
    """Reuse an existing local UI, or serve one for this training process."""
    url = "http://127.0.0.1:7860"
    try:
        with urlopen(url, timeout=1) as response:
            page = response.read().decode("utf-8", errors="replace")
        if "trackio" in page.lower():
            print(f"Trackio 看板：{url}/?project={project}（复用已有服务）")
        else:
            print("端口 7860 已被其他服务占用；训练继续，仅记录 Trackio 数据。")
        return None
    except (URLError, TimeoutError, OSError):
        pass
    try:
        server, *_ = api.show(
            project=project,
            host="127.0.0.1",
            server_port=7860,
            share=False,
            open_browser=False,
            block_thread=False,
        )
        return server
    except OSError as error:
        print(f"Trackio 看板启动失败，训练继续：{error}")
        return None


class LocalMonitor:
    def __init__(self, output: Path, config: dict[str, Any], resume: bool = False) -> None:
        # Trackio resolves its storage directory on import. Keep this process local,
        # even if the user's shell has a remote Trackio destination configured.
        os.environ.setdefault("TRACKIO_DIR", str(Path(".local/training/trackio").resolve()))
        os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
        for key in (
            "TRACKIO_SPACE_ID",
            "TRACKIO_SERVER_URL",
            "TRACKIO_BUCKET_ID",
            "TRACKIO_DATASET_ID",
            "TRACKIO_WEBHOOK_URL",
        ):
            os.environ.pop(key, None)
        import trackio

        self.diagnostics = config["logging"].get("diagnostics", False)
        self.api: Any = trackio
        project = config["logging"].get("project", "autospire")
        if project == "autospire-rl":
            os.environ.setdefault(
                "TRACKIO_PLOT_ORDER",
                "overview/*,evaluation/macro/*,sampling/all/*,learning/*,"
                "evaluation/*,sampling/*,initial_policy/*,runtime/*,diagnostics/*",
            )
        suffix = hashlib.sha256(str(output.resolve()).encode()).hexdigest()[:8]
        self.run: Any = trackio.init(
            project=project,
            name=f"{output.name}-{suffix}",
            config=config,
            resume="allow" if resume else "never",
            embed=False,
            auto_log_gpu=False,
            auto_log_cpu=False,
        )
        self.dashboard = (
            start_dashboard(self.api, project) if config["logging"].get("dashboard", True) else None
        )

    def log(self, values: dict[str, Any], step: int) -> None:
        if not self.diagnostics:
            keep = {
                "train/step_token_ce",
                "validation/token_ce",
                "validation/exact_action_accuracy",
                "validation/domain/combat/exact_action_accuracy",
                "validation/domain/noncombat/exact_action_accuracy",
                "health/entity_collapse_fraction",
                "train/gradient_norm",
                "train/clipped_fraction",
                "train/samples_per_second",
            }
            values = {key: value for key, value in values.items() if key in keep}
        if values:
            self.run.log(values, step=step)

    def table(self, rows: list[list[Any]]) -> Any:
        return self.api.Table(
            columns=[
                "sample",
                "phase",
                "human_action",
                "predicted_action",
                "prefix",
                "candidates",
                "probabilities",
            ],
            data=rows,
        )

    def close(self) -> None:
        try:
            self.run.finish()
        finally:
            if self.dashboard is not None:
                self.dashboard.close()


def fixed_records(records: Iterable[Any], size: int, seed: int) -> list[Any]:
    """Uniform reservoir selection without consuming the training RNG."""
    rng = random.Random(seed)
    result = []
    for index, record in enumerate(records):
        if index < size:
            result.append(record)
        else:
            slot = rng.randrange(index + 1)
            if slot < size:
                result[slot] = record
    return result


def sample_labels(observation: Any) -> tuple[str, str]:
    context = next(e for e in observation.entities if e.entity_type == "context")
    return (
        context.categories["phase"],
        "combat" if context.numbers["round"].value is not None else "noncombat",
    )


class DecisionMetrics:
    """Teacher-forced token metrics plus free-running complete-action accuracy."""

    def __init__(self) -> None:
        self.groups: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
        self.choices: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0])

    def add(
        self, model: Any, memory: Any, spaces: Any, actions: Any, labels: list[tuple[str, str]]
    ) -> tuple[Any, list[Any]]:
        predictions = model.act(memory, spaces)
        details: list[Any] = []
        for i, (action, prediction, space) in enumerate(zip(actions, predictions, spaces)):
            probability = math.prod(1 / len(space.options(action[:k])) for k in range(len(action)))
            phase, domain = labels[i]
            for group in ("all", f"domain/{domain}", f"phase/{phase}", f"action/{action[0]}"):
                values = self.groups[group]
                values[0] += 1
                if probability < 1:
                    values[1] += 1
                    values[2] += action == prediction
                    values[3] += probability
        for step in range(max(map(len, actions))):
            active = [i for i, a in enumerate(actions) if step < len(a)]
            scores = model.score(
                memory.select(active),
                [actions[i][:step] for i in active],
                [spaces[i] for i in active],
            )
            for row, i in enumerate(active):
                options = scores.tokens[row]
                logits = scores.logits[row, : len(options)]
                target = options.index(actions[i][step])
                ce = -logits.log_softmax(-1)[target].item()
                phase, domain = labels[i]
                for group in (
                    "all",
                    f"domain/{domain}",
                    f"phase/{phase}",
                    f"action/{actions[i][0]}",
                ):
                    self.groups[group][4] += ce
                    token_values = self.choices[f"tokens/{group}"]
                    token_values[0] += 1
                if len(options) > 1:
                    kind = "symbol" if actions[i][step] in SYMBOLS else "entity"
                    for group in ("choice/all", f"choice/{kind}", f"choice/domain/{domain}"):
                        values = self.choices[group]
                        values[0] += 1
                        values[1] += ce
                        values[2] += int(logits.argmax().item() == target)
                    probs = logits.softmax(-1)
                    entity_indices = [j for j, token in enumerate(options) if token not in SYMBOLS]
                    spread = None
                    if len(entity_indices) > 1:
                        entity_logits = logits[entity_indices]
                        spread = (entity_logits.max() - entity_logits.min()).item()
                    top = logits.topk(2).values
                    details.append((
                        i,
                        step,
                        options,
                        probs.tolist(),
                        -(probs * probs.clamp_min(1e-30).log()).sum().item()
                        / math.log(len(options)),
                        (top[0] - top[1]).item(),
                        spread,
                    ))
        return predictions, details

    def result(self) -> dict[str, float]:
        result = {}
        for group, (samples, decisions, correct, baseline, ce) in self.groups.items():
            prefix = "" if group == "all" else group + "/"
            result.update({
                prefix + "samples": samples,
                prefix + "nontrivial_decisions": decisions,
                prefix + "exact_action_accuracy": correct / max(1, decisions),
                prefix + "uniform_legal_prefix_accuracy": baseline / max(1, decisions),
                prefix + "token_ce": ce / max(1, self.choices[f"tokens/{group}"][0]),
            })
        for group, (count, ce, correct) in self.choices.items():
            if group.startswith("choice/"):
                result.update({
                    group + "/count": count,
                    group + "/ce": ce / max(1, count),
                    group + "/accuracy": correct / max(1, count),
                })
        return result


@torch.no_grad()
@torch.compiler.set_stance("force_eager")  # type: ignore[untyped-decorator]
def probe(
    model: Any, samples: list[Any], batch_size: int = 8, *, diagnostics: bool = False
) -> tuple[dict[str, float], list[list[Any]]]:
    """Eager diagnostic hooks avoid recompiling training graphs; preserve mode/RNG."""
    started = time.perf_counter()
    training = model.training
    cpu_rng = torch.get_rng_state()
    python_rng = random.getstate()
    device = model.device.type
    device_rng = (
        torch.mps.get_rng_state()
        if device == "mps"
        else torch.cuda.get_rng_state_all()
        if device == "cuda"
        else None
    )
    hooks = []
    layer_stats: dict[str, list[float]] = defaultdict(list)
    current_pairs: list[tuple[int, int, int]] = []
    metrics = DecisionMetrics()
    rows: list[list[Any]] = []
    entropy, margins, spreads = [], [], []

    def hook(name: str) -> Any:
        def record(module: Any, inputs: Any, output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            for row, a, b in current_pairs:
                x, y = hidden[row, a], hidden[row, b]
                layer_stats[name + "/max_abs_difference"].append((x - y).abs().max().item())
                layer_stats[name + "/relative_difference"].append(
                    ((x - y).norm() / ((x.norm() + y.norm()) / 2).clamp_min(1e-12)).item()
                )
                layer_stats[name + "/norm"].append(x.norm().item())

        return record

    try:
        model.eval()
        if diagnostics:
            hooks.append(model.entities.register_forward_hook(hook("input")))
        for index, layer in enumerate(model.encoder.layer):
            if diagnostics or index == len(model.encoder.layer) - 1:
                hooks.append(layer.register_forward_hook(hook(f"layer_{index + 1}")))
        for offset in range(0, len(samples), batch_size):
            chunk = samples[offset : offset + batch_size]
            observations, spaces, actions = zip(*chunk)
            batch = collate(observations, model.vocabulary).to(model.device)
            current_pairs = []
            for row, obs in enumerate(observations):
                cards = [e for e in obs.entities if e.entity_type == "card"]
                pair = next(
                    (
                        (a.ref, b.ref)
                        for a in cards
                        for b in cards
                        if a.categories["kind"] != b.categories["kind"]
                    ),
                    None,
                )
                if pair:
                    current_pairs.append((
                        row,
                        batch.references[row].index(pair[0]),
                        batch.references[row].index(pair[1]),
                    ))
            memory = model.encode(batch)
            if not diagnostics:
                continue
            labels = [sample_labels(obs) for obs in observations]
            predictions, details = metrics.add(model, memory, spaces, actions, labels)
            for row, step, options, probs, ent, margin, spread in details:
                entropy.append(ent)
                margins.append(margin)
                if spread is not None:
                    spreads.append(spread)
                if offset + row < 8:
                    names = {
                        e.ref: e.categories.get("kind", e.entity_type)
                        for e in observations[row].entities
                    }

                    def describe(tokens: Any) -> str:
                        return json.dumps([names.get(t, t) for t in tokens], ensure_ascii=False)

                    rows.append([
                        offset + row,
                        labels[row][0],
                        describe(actions[row]),
                        describe(predictions[row]),
                        describe(actions[row][:step]),
                        describe(options),
                        json.dumps(probs),
                    ])
        result = metrics.result()
        for name, values in layer_stats.items():
            result[f"representation/{name}/median"] = statistics.median(values)
            if name.endswith("max_abs_difference"):
                result[f"representation/{name}/below_1e-5_fraction"] = sum(
                    v < 1e-5 for v in values
                ) / len(values)
                result[f"representation/{name}/pairs"] = len(values)
        for name, values in (
            ("normalized_entropy", entropy),
            ("top2_margin", margins),
            ("entity_score_spread", spreads),
        ):
            if values:
                result[f"candidates/{name}/median"] = statistics.median(values)
                result[f"candidates/{name}/count"] = len(values)
        if spreads:
            result["candidates/entity_tie_fraction"] = sum(v < 1e-5 for v in spreads) / len(spreads)
        result["seconds"] = time.perf_counter() - started
        return result, rows
    finally:
        for handle in hooks:
            handle.remove()
        model.train(training)
        torch.set_rng_state(cpu_rng)
        random.setstate(python_rng)
        if device == "mps":
            torch.mps.set_rng_state(cast(torch.Tensor, device_rng))
        elif device == "cuda":
            torch.cuda.set_rng_state_all(cast(list[torch.Tensor], device_rng))
