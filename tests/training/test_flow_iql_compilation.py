"""Exercise compiled action encoding through the real staged training loop."""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor
from torch._dynamo import config as dynamo_config

from monitoring.terminal import TrainingUI
from tests.training.test_flow_iql_workflow import _fixture
from training.flow_iql import train


def test_compiled_action_training_preserves_three_stage_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, inputs = _fixture(tmp_path)
    inputs = replace(inputs, train=(0,), validation=(1,))
    args.eval_action_limit = 1
    args.inference_cache_directory = None
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)

    compile_tensor = torch.compile
    compiled_entries: list[str] = []

    def compile_aot[**P](function: Callable[P, Tensor], *, backend: str, fullgraph: bool,
                        dynamic: bool, options: dict[str, bool] | None = None,
                        ) -> Callable[P, Tensor]:
        assert backend == 'inductor' and fullgraph and dynamic and options is None
        compiled_entries.append(str(getattr(function, '__name__')))
        compiled: Callable[P, Tensor] = compile_tensor(
            function, backend='aot_eager', fullgraph=True, dynamic=True,
        )
        return compiled

    monkeypatch.setattr(torch, 'compile', compile_aot)
    args.output = tmp_path / 'compiled'
    args.compile_targets = ['action_encoder']
    torch._dynamo.reset()
    try:
        # No resets between BC, development, MC, joint, and target forwards.
        with dynamo_config.patch(recompile_limit=8):
            assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
        actual = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
        assert compiled_entries and set(compiled_entries) == {'_tensor_stack'}
        assert actual['completed_stages'] == ['bc', 'mc', 'joint']
        assert actual['global_updates'] == baseline['global_updates'] == 3
        assert [row['stage'] for row in actual['validations']] == ['bc', 'mc', 'joint']
        for section in ('model', 'ema'):
            assert actual[section].keys() == baseline[section].keys()
            for name, expected in baseline[section].items():
                if isinstance(expected, Tensor):
                    observed = actual[section][name]
                    if name.endswith('attention.in_proj_bias'):
                        # Key bias cancels in softmax; AdamW can amplify its
                        # near-zero gradient roundoff after masked padding.
                        for target, value, tolerance in zip(
                            expected.chunk(3), observed.chunk(3), (2e-6, 2e-5, 2e-6),
                            strict=True,
                        ):
                            torch.testing.assert_close(value, target, rtol=2e-4, atol=tolerance)
                    else:
                        torch.testing.assert_close(observed, expected, rtol=2e-4, atol=2e-6,
                                                   msg=lambda message: f'{section}/{name}: {message}')
                else:
                    assert actual[section][name] == expected
        for expected, observed in zip(baseline['validations'], actual['validations'], strict=True):
            expected_metrics, observed_metrics = expected['groups']['all'], observed['groups']['all']
            assert observed_metrics['unweighted_flow_loss'] == pytest.approx(
                expected_metrics['unweighted_flow_loss'], rel=2e-5, abs=2e-6)
            assert observed_metrics['complete_action_match'] == expected_metrics['complete_action_match']
        for name in ('rng', 'flow_rng'):
            torch.testing.assert_close(actual[name], baseline[name], rtol=0, atol=0)
    finally:
        torch._dynamo.reset()
