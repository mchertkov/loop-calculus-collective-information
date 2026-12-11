"""Replay offline controls or the published frozen split in a new, empty directory."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import common_refine as context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('part', choices=('controls', 'public', 'frozen'))
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    out = args.directory.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise SystemExit('Choose an empty destination.')
    # The historical scientific imports also add directories containing evaluate.py.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    archive = context.DIR
    context.DIR = out
    if args.part == 'controls':
        from controls import run
        run()
        return
    if args.part == 'public':
        from panel import PUBLIC, public_response, public_windows, resids
        from local_updates import run as local
        from curvature import run as curvature
        for name, function, indices in [
            ('dev-susceptibility', public_response, range(7)),
            ('dev-windows', public_windows, [0, 1, 4, 5, 6]),
            ('dev-bounds', resids, [0, 1, 5, 6]),
            ('local', local, [0, 1, 5, 6]),
            ('curvature', curvature, [0, 1, 6]),
        ]:
            for i in indices:
                result, cpu = context.timed(function, PUBLIC[i])
                context.dump(f'{name}-{i}', dict(**result, total_cpu=cpu))
        return
    shutil.copyfile(archive/'registration.json', out/'registration.json')
    import importlib.util
    evaluator = Path(__file__).with_name('evaluate.py')
    spec = importlib.util.spec_from_file_location('refinement_frozen_evaluation', evaluator)
    evaluate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluate)
    assert evaluate.DIR == out
    evaluate.predict()
    evaluate.score()
    get = lambda directory: json.loads((directory/'scores.json').read_text())['cases']
    gaps = []
    for before, after in zip(get(archive), get(out), strict=True):
        assert before['key'] == after['key']
        gaps.append(abs(before['truth']-after['truth']))
        for name, result in before['methods'].items():
            replay = after['methods'][name]
            assert result['passed'] == replay['passed']
            if result['error'] is None:
                assert replay['error'] is None
            else:
                gaps.append(abs(result['error']-replay['error']))
    maximum = max(gaps)
    if maximum > 1e-9:
        raise ArithmeticError(f'Frozen replay differed by {maximum}')
    context.dump('replay-check', dict(values=len(gaps), maximum_gap=maximum,
                                      tolerance=1e-9, matched_decisions=True))
    print('Frozen replay compared', len(gaps), 'values. Maximum gap', maximum)


if __name__ == '__main__':
    main()
