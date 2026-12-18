"""Compare two result files value by value. Exit 1 on any mismatch.

Used for level1/results.json, where a few Bessel-correlation values can differ
in the last bit across BLAS builds (~1e-16); the sim/ outputs are compared
byte for byte instead.
"""
import json, math, sys

def walk(a, b, path, tol, bad):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a.keys() | b.keys():
            if k not in a or k not in b:
                bad.append(f'{path}/{k}: missing')
            else:
                walk(a[k], b[k], f'{path}/{k}', tol, bad)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            bad.append(f'{path}: length {len(a)} vs {len(b)}')
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f'{path}[{i}]', tol, bad)
    elif isinstance(a, float) or isinstance(b, float):
        if not math.isclose(a, b, rel_tol=tol, abs_tol=tol):
            bad.append(f'{path}: {a} vs {b}')
    elif a != b:
        bad.append(f'{path}: {a!r} vs {b!r}')

if __name__ == '__main__':
    bad = []
    walk(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), '', 1e-12, bad)
    print('\n'.join(bad[:20]))
    sys.exit(1 if bad else 0)
