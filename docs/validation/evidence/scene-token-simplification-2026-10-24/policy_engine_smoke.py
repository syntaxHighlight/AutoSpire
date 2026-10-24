"""Bounded new-policy -> complete action -> native engine smoke; no training."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Any

import torch

from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.engine import EngineClient
from game.observation import ObservationAdapter
from policy.scene_trace import PolicySession, SceneTraceConfig, SceneTracePolicy

ENGINE = Path(os.environ['AUTOSPIRE_ENGINE'])
SEED = 19
ASCENSION = 0


def model_for(raw: dict[str, Any], catalog: dict[str, Any], *, seed: int) -> tuple[SceneTracePolicy, PolicySession]:
    adapter = ObservationAdapter(game_build='24724944', ascension=ASCENSION)
    observation = adapter.encode(raw)
    vocabulary = Vocabulary.from_observations([observation]).with_catalog(catalog)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    config = SceneTraceConfig(vocabulary=vocabulary, dimension=16, heads=2,
                              scene_layers=1, trace_layers=1, summary_tokens=2,
                              max_entities=4096, max_action_tokens=512,
                              max_trace_tokens=512, scene_loops=1, trace_loops=1,
                              trace_heads=2)
    model = SceneTracePolicy(config).eval()
    return model, PolicySession(model)


def policy_steps(client: EngineClient, initial: dict[str, Any], catalog: dict[str, Any], *,
                 limit: int, seed: int) -> list[dict[str, Any]]:
    model, session = model_for(initial, catalog, seed=seed)
    adapter = ObservationAdapter(game_build='24724944', ascension=ASCENSION)
    current = initial
    receipts: list[dict[str, Any]] = []
    for _ in range(limit):
        if current.get('decision') == 'game_over':
            break
        observation = adapter.encode(current)
        space = ActionSpace.from_response(current)
        tokens = session.act(observation, space)
        command = space.command(tokens, revision=space.revision)
        next_state = client.submit(tokens, revision=space.revision)
        receipts.append({'decision': current.get('decision'), 'tokens': tokens,
                         'command': command, 'next_decision': next_state.get('decision'),
                         'history_length': session.history_length})
        current = next_state
    if not receipts:
        raise RuntimeError(f'policy took no action; initial decision={initial.get("decision")}')
    return receipts


def combat() -> dict[str, Any]:
    with EngineClient(ENGINE, timeout=25, allow_debug=True) as client:
        client.request({'cmd': 'start_run', 'character': 'Ironclad', 'seed': 'policy-smoke-combat'})
        client.request({'cmd': 'set_player', 'hp': 1000, 'max_hp': 1000,
                        'deck': ['STRIKE_IRONCLAD'] * 6 + ['DEFEND_IRONCLAD'] * 6})
        catalog = client.request({'cmd': 'autospire_catalog'})
        state = client.request({'cmd': 'enter_room', 'type': 'combat',
                                'encounter': 'SHRINKER_BEETLE_WEAK'})
        receipts = policy_steps(client, state, catalog, limit=2, seed=SEED)
        return {'scenario': 'combat', 'max_complete_actions': 2, 'receipts': receipts}


def nested() -> dict[str, Any]:
    with EngineClient(ENGINE, timeout=25, allow_debug=True) as client:
        client.request({'cmd': 'start_run', 'character': 'Regent', 'seed': 'policy-smoke-nested'})
        client.request({'cmd': 'set_player', 'hp': 1000, 'max_hp': 1000,
                        'deck': ['GLOW'] * 6 + ['FOREGONE_CONCLUSION'] * 6})
        catalog = client.request({'cmd': 'autospire_catalog'})
        state = client.request({'cmd': 'enter_room', 'type': 'combat',
                                'encounter': 'SHRINKER_BEETLE_WEAK'})
        setup: list[str] = []
        space = ActionSpace.from_response(state)
        foregone = next((card for card in state['autospire']['cards']
                         if card['zone'] == 'hand' and card['kind'] == 'CARD.FOREGONE_CONCLUSION'), None)
        if foregone is None:
            raise RuntimeError('fixed nested fixture did not draw FOREGONE_CONCLUSION')
        parent = ('play_card', foregone['ref'])
        if parent not in space.commands:
            raise RuntimeError('FOREGONE_CONCLUSION is absent from legal complete actions')
        state = client.submit(parent, revision=space.revision)
        setup.append('play_card')
        if state.get('decision') != 'card_select':
            space = ActionSpace.from_response(state)
            end_turn = ('end_turn',)
            if end_turn not in space.commands:
                raise RuntimeError(f'expected nested selection or end_turn; got {state.get("decision")}')
            state = client.submit(end_turn, revision=space.revision)
            setup.append('end_turn')
        if state.get('decision') != 'card_select':
            raise RuntimeError(f'fixed nested fixture did not reach card_select: {state.get("decision")}')
        receipts = policy_steps(client, state, catalog, limit=1, seed=SEED)
        return {'scenario': 'nested_card_selection', 'setup_native_actions': setup,
                'max_policy_complete_actions': 1, 'receipts': receipts}


def crystal() -> dict[str, Any]:
    with EngineClient(ENGINE, timeout=25, allow_debug=True) as client:
        client.request({'cmd': 'start_run', 'character': 'Defect', 'seed': 'policy-smoke-crystal',
                        'ascension': ASCENSION})
        client.request({'cmd': 'set_player', 'gold': 1000})
        catalog = client.request({'cmd': 'autospire_catalog'})
        state = client.request({'cmd': 'enter_room', 'type': 'event', 'event': 'CRYSTAL_SPHERE'})
        option = next(c for c in state['autospire']['choices']
                      if c['kind'].endswith('.UNCOVER_FUTURE'))
        space = ActionSpace.from_response(state)
        state = client.submit(('choose_option', option['ref']), revision=space.revision)
        receipts = policy_steps(client, state, catalog, limit=2, seed=SEED)
        return {'scenario': 'crystal', 'setup_native_actions': ['UNCOVER_FUTURE'],
                'max_policy_complete_actions': 2, 'receipts': receipts}


def main() -> None:
    random.seed(SEED)
    torch.manual_seed(SEED)
    results = []
    for run in (combat, nested, crystal):
        result = run()
        print(json.dumps(result, default=list), flush=True)
        results.append(result)
    Path('/tmp/autospire-scene-token-validation/policy-engine-smoke.json').write_text(
        json.dumps(results, indent=2, default=list) + '\n')


if __name__ == '__main__':
    main()
