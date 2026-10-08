import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.cli.status import report, resolve_output

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location('train_entry', ROOT / 'src/autospire/cli/train.py')
entry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(entry)


@pytest.mark.parametrize('stage,module', [('imitation', 'autospire.cli.imitation'), ('ppo', 'autospire.cli.rl')])
def test_unified_entry_dispatches_overrides_without_mutating_process_argv(monkeypatch, stage, module):
    calls = []
    monkeypatch.setitem(sys.modules, module, SimpleNamespace(main=lambda args: calls.append(args) or 0))
    original = list(sys.argv)
    assert entry.main(['--stage', stage, '--config', 'experiment.yaml', '--output', 'run',
                       '--device', 'cpu', '--resume']) == 0
    assert calls == [['--device', 'cpu', '--config', 'experiment.yaml', '--output', 'run',
                      '--resume', *(['latest'] if stage == 'imitation' else [])]]
    assert sys.argv == original


def test_imitation_explicit_dataset_does_not_inject_default_config(monkeypatch):
    calls = []
    monkeypatch.setitem(sys.modules, 'autospire.cli.imitation',
                        SimpleNamespace(main=lambda args: calls.append(args) or 130))
    assert entry.main(['--stage', 'imitation', '--dataset=data', '--resume', 'point.pt']) == 130
    assert calls == [['--dataset=data', '--resume', 'point.pt']]


def test_ppo_rejects_checkpoint_path_before_starting_training():
    with pytest.raises(SystemExit) as error:
        entry.main(['--stage', 'ppo', '--resume', 'point.pt'])
    assert error.value.code == 2


@pytest.mark.parametrize('stage', ['imitation', 'ppo'])
def test_stage_help_works_from_real_entry(stage):
    result = subprocess.run([sys.executable, str(ROOT / 'src/autospire/cli/train.py'), '--stage', stage,
                             '--help'], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert '--resume' in result.stdout and '--config' in result.stdout


def test_status_resolves_existing_yaml_layout_and_output_override(tmp_path):
    config = tmp_path / 'imitation.yaml'
    config.write_text('output:\n  directory: runs/imitation\ndata:\n  dataset: data/source\n')
    assert resolve_output('imitation', config, None) == Path('runs/imitation')
    assert resolve_output('imitation', config, tmp_path) == tmp_path
    config.write_text('output: runs/ppo\n')
    assert resolve_output('ppo', config, None) == Path('runs/ppo')


def test_imitation_status_reads_saved_learning_effect_without_modifying_run(tmp_path, capsys):
    metrics = tmp_path / 'bootstrap-metrics.json'
    metrics.write_text(json.dumps({'epochs': [{'epoch': 2, 'train_token_ce': 0.5,
                        'validation': {'token_ce': 0.6, 'exact_action_accuracy': 0.75}}]}))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert entry.main(['--stage', 'imitation', '--status', '--output', str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert '75.0%' in output and '0.6000' in output
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_ppo_status_labels_snapshot_as_potentially_stale(tmp_path):
    (tmp_path / 'progress.json').write_text(json.dumps({
        'phase': '采样', 'status': 'running', 'updated_at': '2026-10-06T08:00:00+00:00',
        'completed': 10, 'total': 100, 'checkpoint_round': 2,
    }))
    text = report('ppo', tmp_path)
    assert '不代表进程仍存活' in text and '10/100' in text
    assert '尚无完整配对比较' in text


def test_status_does_not_import_torch_or_start_an_engine(tmp_path):
    code = ("import sys; from autospire.cli.status import report; "
            "from pathlib import Path; report('ppo', Path(sys.argv[1])); "
            "assert 'torch' not in sys.modules; assert 'autospire.game.engine' not in sys.modules")
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], cwd=ROOT, check=True)
