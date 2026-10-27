"""Export/validate TD certificates; never starts preprocessing or native replay."""

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('export', 'validate'))
    parser.add_argument('--prepared', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-hash', action='append')
    parser.add_argument('--dataset-fingerprint')
    args = parser.parse_args(argv)
    try:
        if args.command == 'export':
            from training.data.transition_export import export_prepared_transitions

            if args.prepared is None:
                raise ValueError('--prepared is required for export')
            report = export_prepared_transitions(args.prepared, args.output, run_hashes=args.run_hash)
        else:
            from training.data.transitions import load_transition_sidecar

            if args.dataset_fingerprint is None:
                raise ValueError('--dataset-fingerprint is required for validation')
            certificates = load_transition_sidecar(args.output,
                dataset_fingerprint=args.dataset_fingerprint)
            report = dict(trajectories=len(certificates), valid=True)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 0
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
