"""Verify an updated checkpoint on the selected device against a fixed CPU decision."""

import argparse
import asyncio
import hashlib
import json
from pathlib import Path

import torch

from autospire.config import ModelConfig
from autospire.engine.rust_session import RustEngineSession
from autospire.engine.session import EngineOptions
from autospire.rollouts.recipe_collection import recipe_vocabulary
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training._support import _optimizer, _training_optimizer_state
from autospire.training.checkpoint import load_checkpoint
from kernels.torch_device import default_device


async def check(store: Path, number: int) -> None:
    root = Path(__file__).resolve().parents[1]
    async with await RustEngineSession.launch(EngineOptions(repository=root, fork=Path("vendor/spire-sim"))) as session:
        vocab = recipe_vocabulary(await session.load_catalog())
        await session.install_recipe_vocabulary(vocab.message, critic_inputs=True)
        checkpoint = load_checkpoint(store, number, vocabulary={
            "recipeVocabularyID": vocab.message.vocabulary_id, "tableSize": vocab.table_size,
            "criticMoveVocabularyID": session.critic_move_vocabulary_id, "criticMoveCount": session.critic_move_count,
        })
        reply = await session.start_recipe_run("batch008-fixed")
        decision = reply.successor.bind(vocab, privileged=True)
        assert decision.routes is not None
        meta = checkpoint.metadata
        config = ModelConfig.from_json(meta.model_configuration)
        outputs = {}
        forward_ms = []
        for device in dict.fromkeys((torch.device("cpu"), default_device())):
            model = recipe_policy(vocab.table_size, config, critic_move_count=session.critic_move_count, device=device)
            model.load_weights(list(checkpoint.weights.items()), strict=True)
            optimizer = _optimizer(
                model, meta.optimizer_configuration, checkpoint.optimizer_state, expected_updates=meta.optimizer_updates,
            )
            for actual, expected in (
                (model.state_dict(), checkpoint.weights),
                (_training_optimizer_state(model, optimizer), checkpoint.optimizer_state),
            ):
                assert actual.keys() == expected.keys()
                for key, tensor in actual.items():
                    torch.testing.assert_close(tensor.cpu(), expected[key].cpu(), rtol=0, atol=0, msg=key)
            with torch.inference_mode():
                prepared = model.prepare_decision(decision, character="CHARACTER.IRONCLAD")
                result, = model.decisions([prepared], [None])
                scores = result.root_log_probs.cpu()
                assert scores.numel() > 1
                outputs[str(device)] = scores.tolist()
                if device.type == "cuda":
                    # Event intervals include stream idle gaps. The first dispatch above warms up the kernels.
                    stream = torch.cuda.current_stream(device)
                    for _ in range(10):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record(stream)
                        model.decisions([prepared], [None])
                        end.record(stream)
                        end.synchronize()
                        forward_ms.append(start.elapsed_time(end))
                torch.testing.assert_close(scores, torch.tensor(outputs["cpu"]), rtol=0, atol=0.005)
        print(json.dumps({
            "files": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in meta.directory.iterdir() if p.is_file()},
            "vocabulary": meta.vocabulary, "round": meta.completed_rounds, "evaluated": meta.evaluated_round,
            "updates": meta.optimizer_updates, "policy": meta.online_policy_id, "curriculum": meta.curriculum_state,
            "parameters": len(checkpoint.weights), "optimizer": len(checkpoint.optimizer_state),
            "operations": [a.operation for a in decision.routes.actions], "logp": outputs, "cuda_event_ms": forward_ms,
        }))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store", type=Path)
    parser.add_argument("number", type=int)
    args = parser.parse_args()
    asyncio.run(check(args.store, args.number))
