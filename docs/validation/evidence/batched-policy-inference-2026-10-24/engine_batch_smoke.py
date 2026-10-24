from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import torch

from game.actions import ActionSpace
from game.engine import EngineClient
from game.observation import ObservationAdapter
from policy.scene_trace import PolicySession, SceneTraceConfig, SceneTracePolicy
from policy.contracts import SYMBOLS
from encoding.tensors import Vocabulary

ENGINE = Path(os.environ['AUTOSPIRE_ENGINE'])
ASCENSION = 0
LIMIT = 2


def paired_sessions(clients: list[EngineClient], states: list[dict[str, Any]],
                    catalogs: list[dict[str, Any]], label: str):
    adapter = ObservationAdapter(game_build='24724944', ascension=ASCENSION)
    observations = [adapter.encode(state) for state in states]
    vocabulary = Vocabulary.from_observations(observations).with_catalog(catalogs[0])
    torch.manual_seed(191)
    config = SceneTraceConfig(vocabulary, dimension=16, heads=2, trace_heads=2,
                              summary_tokens=2, scene_layers=1, trace_layers=1,
                              scene_loops=1, trace_loops=1, max_trace_tokens=64,
                              max_action_tokens=128)
    model = SceneTracePolicy(config).to('mps').eval()
    model.inference_precision = 'bf16'
    model.set_compilation_targets(['scene', 'action_encoder', 'query_head'])
    sessions = [PolicySession(model, seed=300 + i) for i in range(len(clients))]
    receipts = [[] for _ in clients]
    for turn in range(LIMIT):
        spaces = [ActionSpace.from_response(state) for state in states]
        started = time.perf_counter()
        tokens, log_probs = PolicySession.act_batch(sessions, observations, spaces,
                                                    sample=(turn == 1))
        torch.mps.synchronize()
        for i, (client, space, action, log_prob) in enumerate(
            zip(clients, spaces, tokens, log_probs, strict=True)
        ):
            command = space.command(action, revision=space.revision)
            states[i] = client.submit(action, revision=space.revision)
            receipts[i].append({
                'turn': turn, 'decision': states[i].get('decision'), 'action': action,
                'log_prob': float(log_prob.cpu()), 'command_validated': bool(command),
                'history_length': sessions[i].history_length,
                'batch_wall_ms': (time.perf_counter() - started) * 1000,
            })
            observations[i] = adapter.encode(states[i])
    return {'scenario': label, 'precision': 'bf16', 'compiled_targets': list(model.compilation_targets),
            'max_policy_decisions': LIMIT, 'receipts': receipts}


def combat() -> dict[str, Any]:
    with EngineClient(ENGINE, timeout=25, allow_debug=True) as first, \
            EngineClient(ENGINE, timeout=25, allow_debug=True) as second:
        clients = [first, second]
        states = []
        catalogs = []
        for i, client in enumerate(clients):
            client.request({'cmd': 'start_run', 'character': 'Ironclad', 'seed': f'batch-combat-{i}'})
            client.request({'cmd': 'set_player', 'hp': 1000, 'max_hp': 1000,
                            'deck': ['STRIKE_IRONCLAD'] * 6 + ['DEFEND_IRONCLAD'] * 6})
            catalogs.append(client.request({'cmd': 'autospire_catalog'}))
            states.append(client.request({'cmd': 'enter_room', 'type': 'combat',
                                          'encounter': 'SHRINKER_BEETLE_WEAK'}))
        return paired_sessions(clients, states, catalogs, 'combat')


def nested() -> dict[str, Any]:
    with EngineClient(ENGINE, timeout=25, allow_debug=True) as first, \
            EngineClient(ENGINE, timeout=25, allow_debug=True) as second:
        clients = [first, second]
        states = []
        catalogs = []
        for i, client in enumerate(clients):
            client.request({'cmd': 'start_run', 'character': 'Regent', 'seed': f'batch-nested-{i}'})
            client.request({'cmd': 'set_player', 'hp': 1000, 'max_hp': 1000,
                            'deck': ['GLOW'] * 6 + ['FOREGONE_CONCLUSION'] * 6})
            catalog = client.request({'cmd': 'autospire_catalog'})
            raw = client.request({'cmd': 'enter_room', 'type': 'combat',
                                  'encounter': 'SHRINKER_BEETLE_WEAK'})
            space = ActionSpace.from_response(raw)
            card = next(e for e in raw['autospire']['cards']
                        if e['zone'] == 'hand' and e['kind'] == 'CARD.FOREGONE_CONCLUSION')
            raw = client.submit(('play_card', card['ref']), revision=space.revision)
            if raw.get('decision') != 'card_select':
                space = ActionSpace.from_response(raw)
                raw = client.submit(('end_turn',), revision=space.revision)
            if raw.get('decision') != 'card_select':
                raise RuntimeError('bounded nested fixture did not reach card_select')
            catalogs.append(catalog)
            states.append(raw)
        return paired_sessions(clients, states, catalogs, 'nested-card-selection')


def crystal() -> dict[str, Any]:
    with EngineClient(ENGINE, timeout=25, allow_debug=True) as first, \
            EngineClient(ENGINE, timeout=25, allow_debug=True) as second:
        clients = [first, second]
        states = []
        catalogs = []
        for i, client in enumerate(clients):
            client.request({'cmd': 'start_run', 'character': 'Defect', 'seed': f'batch-crystal-{i}',
                            'ascension': ASCENSION})
            client.request({'cmd': 'set_player', 'gold': 1000})
            catalogs.append(client.request({'cmd': 'autospire_catalog'}))
            raw = client.request({'cmd': 'enter_room', 'type': 'event', 'event': 'CRYSTAL_SPHERE'})
            option = next(choice for choice in raw['autospire']['choices']
                          if choice['kind'].endswith('.UNCOVER_FUTURE'))
            space = ActionSpace.from_response(raw)
            states.append(client.submit(('choose_option', option['ref']), revision=space.revision))
        return paired_sessions(clients, states, catalogs, 'crystal')


def main() -> None:
    if not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable')
    random.seed(79)
    torch.set_num_threads(2)
    results = [run() for run in (combat, nested, crystal)]
    output = Path('/tmp/autospire-paired-engine-batch-smoke.json')
    output.write_text(json.dumps(results, indent=2, default=list) + '\n')
    print(json.dumps(results, indent=2, default=list))
    print(f'evidence: {output}')


if __name__ == '__main__':
    main()
