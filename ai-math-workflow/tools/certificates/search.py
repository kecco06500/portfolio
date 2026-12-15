#!/usr/bin/env python3
"""Skeleton for an exhaustive search with a positive control and a certificate.

To adapt: define `cases(n)` (the search space, already reduced by symmetry),
`good(n, x)` (the property being searched for) and `KNOWN` (values from the
literature used as a positive control).
Usage: search.py --n 12 --out cert.json
"""
import argparse, hashlib, json, platform, sys, time

KNOWN = {}  # e.g. {5: True, 6: False}: known results for small n, from a cited source


def cases(n):
    """Yield the candidates for parameter n. DOCUMENT the symmetry reduction used."""
    raise NotImplementedError


def good(n, x):
    """The property searched for on candidate x."""
    raise NotImplementedError


def search(n):
    seen, found = 0, None
    for x in cases(n):
        seen += 1
        if good(n, x):
            found = x
            break
    return seen, found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    # 1. positive control: the program must reproduce every known value first
    for m, expected in KNOWN.items():
        _, w = search(m)
        if (w is not None) != expected:
            sys.exit(f"POSITIVE CONTROL FAILED at n={m}: expected {expected}")
    t0 = time.time()
    seen, found = search(a.n)
    cert = dict(n=a.n, exists=found is not None, witness=found, candidates_seen=seen,
                seconds=round(time.time() - t0, 2), machine=platform.platform(),
                source_sha256=hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                positive_control=sorted(KNOWN))
    json.dump(cert, open(a.out, "w"), indent=1, default=str)
    print(json.dumps({k: cert[k] for k in ("n", "exists", "candidates_seen", "seconds")}))


if __name__ == "__main__":
    main()
