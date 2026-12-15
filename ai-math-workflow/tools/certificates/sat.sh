#!/bin/bash
# Usage: sat.sh problem.cnf output_dir
# Solves with kissat; on UNSAT, checks the DRAT proof with drat-trim.
# Records hashes and timings in output_dir/certificate.json.
set -euo pipefail
CNF="$1"; OUT="$2"; mkdir -p "$OUT"
START=$(date +%s)
set +e
kissat -q "$CNF" "$OUT/proof.drat" > "$OUT/kissat.out"; RC=$?
set -e
END=$(date +%s)
case $RC in
  10) RESULT=SAT ;;   # witness in the "v" lines of kissat.out: check it with the independent verifier
  20) RESULT=UNSAT
      drat-trim "$CNF" "$OUT/proof.drat" > "$OUT/drat-trim.out" || true
      grep -q "s VERIFIED" "$OUT/drat-trim.out" && RESULT="UNSAT (DRAT verified)" || RESULT="UNSAT (NOT verified)" ;;
  *)  RESULT="error ($RC)" ;;
esac
cat > "$OUT/certificate.json" <<J
{"cnf": "$CNF", "cnf_sha256": "$(shasum -a 256 "$CNF" | cut -d' ' -f1)",
 "result": "$RESULT", "solver_seconds": $((END-START)),
 "proof_sha256": "$( [ -f "$OUT/proof.drat" ] && shasum -a 256 "$OUT/proof.drat" | cut -d' ' -f1 )",
 "kissat": "$(kissat --version 2>/dev/null | head -1)", "date": "$(date -u +%FT%TZ)"}
J
echo "$RESULT"
