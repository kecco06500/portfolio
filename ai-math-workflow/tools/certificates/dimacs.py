"""Minimal helper to write CNF formulas in DIMACS format with named variables."""


class CNF:
    def __init__(self):
        self.ids, self.clauses = {}, []

    def v(self, *name):
        """Positive literal for the variable identified by a name tuple."""
        if name not in self.ids:
            self.ids[name] = len(self.ids) + 1
        return self.ids[name]

    def add(self, *lits):
        self.clauses.append(list(lits))

    def at_least_one(self, lits):
        self.add(*lits)

    def at_most_one(self, lits):
        lits = list(lits)
        for i in range(len(lits)):
            for j in range(i + 1, len(lits)):
                self.add(-lits[i], -lits[j])

    def write(self, path, comment=""):
        with open(path, "w") as f:
            for line in comment.splitlines():
                f.write(f"c {line}\n")
            f.write(f"p cnf {len(self.ids)} {len(self.clauses)}\n")
            for c in self.clauses:
                f.write(" ".join(map(str, c)) + " 0\n")
