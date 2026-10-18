"""Re-execute complete retained native paths for resource measurement only."""

import argparse
import hashlib
import json
from pathlib import Path

from replay.compilation.pruning import retained_positions
from replay.playback.execution import replay_program


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, action='append', required=True)
    parser.add_argument('--engine', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for path in args.package:
        package = json.loads(path.read_bytes())
        program = package['program']
        original = program['instructions']
        program['instructions'] = [original[i] for i in retained_positions(original)]
        result = replay_program(program, args.engine)
        records = result['records']
        if any(record.get('abandoned') for record in records if record['kind'] == 'action'):
            raise ValueError('effective path still contains abandoned records')
        source = program['metadata']['source']
        name = source['id'] + '.json'
        content = json.dumps(records, separators=(',', ':')).encode()
        (args.output / name).write_bytes(content)
        rows.append(dict(run_hash=source['id'],
                         player_group=source.get('player') or source['id'],
                         seed_hash=hashlib.sha256(source['seed'].encode()).hexdigest(),
                         ascension=source['ascension'], records=name,
                         sha256=hashlib.sha256(content).hexdigest(),
                         measurement_package=str(path.resolve())))
        print(json.dumps(dict(source=source['id'], records=len(records), bytes=len(content))),
              flush=True)
    (args.output / 'trace-manifest.json').write_text(json.dumps(dict(
        format='autospire-traces-v1', training_eligible=False, runs=rows), indent=2) + '\n')


if __name__ == '__main__':
    main()
