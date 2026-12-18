import argparse
import csv
import math
import sys
from contextlib import suppress
from .core import Engine
from .io import load, parse_integer, parse_number


def main() -> int:
    parser = argparse.ArgumentParser(description="Continuous-time KMC; writes CSV to stdout")
    parser.add_argument('model')
    parser.add_argument('steps', nargs='?', type=parse_integer, default=1000)
    parser.add_argument('seed', nargs='?', type=parse_integer, default=1)
    parser.add_argument('until', nargs='?', type=parse_number)
    args = parser.parse_args()
    try:
        if args.until is not None and (not math.isfinite(args.until) or args.until < 0):
            raise ValueError("explicit time limit must be finite and nonnegative")
        model = load(args.model)
        engine = Engine(model, args.seed)
        try:
            writer = csv.writer(sys.stdout, lineterminator='\n')
            writer.writerow(['step', 'time', 'event', 'x', 'y', 'z', *[f'state{i}' for i in range(len(model.state()))]])
            for row in engine.run(args.steps, math.inf if args.until is None else args.until):
                writer.writerow([row.step, format(row.time, '.17g'), row.event, *[format(x, '.17g') for x in row.position], *row.state])
            sys.stdout.flush()
        except OSError:
            # Avoid a second failed flush at interpreter shutdown (exit 120).
            with suppress(OSError):
                sys.stdout.close()
            raise
        print(f"status={engine.status} events={engine.steps} time={engine.time:.17g}", file=sys.stderr)
    except (ValueError, OverflowError, OSError) as exc:
        print(f"ukmc: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
