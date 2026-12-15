#!/usr/bin/env python3
"""Freedom check: is an open statement still really open before we spend time on it?

Works on an Erdos problem (by number), on one Formal Conjectures statement, or on a
classical theorem name.

Usage:
  freedom_check.py 346                              # the whole problem
  freedom_check.py 346 erdos_346.variants.example   # one precise statement
  freedom_check.py --name "Zsigmondy"               # classical theorem (no number)

Verdict: FREE only if every check answered without errors and found no proof.
Any network or API error makes the verdict DOUBTFUL, never FREE.
Writes a .md and .json report in OUT_DIR/freedom/ and, if NOT FREE, a line in
OUT_DIR/discarded/. OUT_DIR defaults to ./workbench (env FREEDOM_OUT_DIR).
Requires: authenticated gh CLI, curl. No language model is called.
"""
import argparse, datetime, json, os, re, subprocess, sys, time, urllib.parse

OUT_DIR = os.path.expanduser(os.environ.get("FREEDOM_OUT_DIR", "./workbench"))
RAW_FC = "https://raw.githubusercontent.com/google-deepmind/formal-conjectures/main/FormalConjectures/ErdosProblems/{n}.lean"
RAW_TEORTH = "https://raw.githubusercontent.com/teorth/erdosproblems/main/data/problems.yaml"
LTS_REPO = "lefttosolve2/open-math-agents"
FC_REPO = "google-deepmind/formal-conjectures"


def sh(cmd, tries=4):
    """Run a command, retrying with backoff. Returns (ok, stdout)."""
    for k in range(tries):
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0:
            return True, p.stdout
        if "rate limit" in p.stderr.lower() or "50" in p.stderr[:200]:
            time.sleep(2 ** k * 5)
            continue
        return False, p.stderr.strip()[:300]
    return False, "too many attempts"


def curl(url):
    return sh(["curl", "-fsSL", "--max-time", "60", url])


def gh_search(kind, q):
    """kind: issues | code. Returns (ok, list of (title/path, url, state))."""
    ok, out = sh(["gh", "api", "-X", "GET", f"search/{kind}", "-f", f"q={q}", "-f", "per_page=50"])
    if not ok:
        return False, out
    items = json.loads(out).get("items", [])
    if kind == "issues":
        return True, [(i["title"], i["html_url"], i["state"]) for i in items]
    return True, [(i["repository"]["full_name"] + "/" + i["path"], i["html_url"], "") for i in items]


def fc_statements(n):
    """Statements of the Formal Conjectures file: name, category, formal_proof, sorry."""
    ok, src = curl(RAW_FC.format(n=n))
    if not ok:
        return False, src, ""
    ns = re.search(r"^namespace\s+(\S+)", src, re.M)
    ns = ns.group(1) if ns else f"Erdos{n}"
    res = []
    for m in re.finditer(r"@\[category ([^\]]*?)\]\s*(?:theorem|lemma)\s+(\S+)", src, re.S):
        attr, name = m.group(1), m.group(2)
        start = m.end()
        nxt = src.find("@[category", start)
        body = src[start: nxt if nxt > 0 else len(src)]
        fp = re.findall(r'formal_proof using \S+ at\s*"([^"]+)"', attr)
        seg = re.split(r"\n(?:/--|@\[|theorem |lemma |def |end )", body, maxsplit=1)[0]
        res.append(dict(name=name, category=attr.split(",")[0].strip(),
                        formal_proof=fp, sorry=bool(re.search(r"\bsorry\b", seg))))
    return True, res, ns


def teorth_entry(n):
    ok, y = curl(RAW_TEORTH)
    if not ok:
        return False, y
    m = re.search(r'^- number: "%s"\n(.*?)(?=^- number:|\Z)' % n, y, re.S | re.M)
    return (True, m.group(1)) if m else (False, "entry not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("number", nargs="?")
    ap.add_argument("statement", nargs="?")
    ap.add_argument("--name", help="classical theorem without an Erdos number")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    today = datetime.date.today().isoformat()
    checks, found, errors = [], [], []

    def record(name, ok, hits, note=""):
        checks.append(dict(check=name, ok=ok, results=hits if ok else [], note=note if ok else hits))
        if not ok:
            errors.append(name)
        elif hits:
            found.append(name)

    keys = []
    if a.number:
        n = a.number
        ok, t = teorth_entry(n)
        if ok:
            st = re.search(r"\n  status:\n    state: \"([^\"]+)\"", "\n" + t)
            note = re.search(r"formal_status:.*?note: >-\n(.*?)\n  \w", t, re.S)
            hits = []
            if note:
                hits.append(("teorth formal_status note", note.group(1).strip().replace("\n", " ")[:400], ""))
            if st and "(Lean)" in st.group(1):
                hits.append(("teorth status " + st.group(1), "", ""))
            record("teorth problems.yaml", True, hits, st.group(1) if st else "")
        else:
            record("teorth problems.yaml", False, t)

        ok, res, ns = fc_statements(n)
        if ok:
            sel = [r for r in res if r["name"] == a.statement] if a.statement else [r for r in res if r["category"].startswith("research")]
            if a.statement and not sel:
                record("Formal Conjectures file", False, f"statement {a.statement} not found")
            else:
                hits = [(r["name"], u, "formal_proof") for r in sel for u in r["formal_proof"]]
                hits += [(r["name"], "", "no sorry in file") for r in sel if not r["sorry"]]
                record("Formal Conjectures file (formal_proof / sorry)", True, hits,
                         "; ".join(f'{r["name"]} [{r["category"]}]' for r in sel))
                keys = [r["name"] for r in sel]
        else:
            record("Formal Conjectures file", False, res)
            ns = f"Erdos{n}"
        if not keys:
            keys = [f"erdos_{n}"]

        # Formal Conjectures PRs with the number in the title
        ok, h = gh_search("issues", f"repo:{FC_REPO} is:pr {n} in:title")
        h = [x for x in h if re.search(rf"\b{n}\b", x[0])] if ok else h
        record("Formal Conjectures PRs (title)", ok, h)
        for c in keys:
            ok, h = gh_search("issues", f'repo:{FC_REPO} is:pr "{c}"')
            record(f"Formal Conjectures PRs mentioning {c}", ok, h)
            # lefttosolve: PRs and proof files on main
            ok, h = gh_search("issues", f'repo:{LTS_REPO} "{c}"')
            record(f"lefttosolve PRs/issues {c}", ok, h)
            path = f"proofs/{ns}.{c}.lean"
            okf, out = sh(["gh", "api", f"repos/{LTS_REPO}/contents/{path}", "--jq", ".html_url"], tries=2)
            if okf:
                record(f"lefttosolve file {path}", True, [(path, out.strip(), "on main")])
            elif "Not Found" in out or "404" in out:
                record(f"lefttosolve file {path}", True, [])
            else:
                record(f"lefttosolve file {path}", False, out)
            okp, page = curl(f"https://lefttosolve.com/p/{ns}.{c}")
            if okp:
                pr = re.search(r"(now proved in Lean|proved in Lean|Lean proof)", page, re.I)
                record(f"lefttosolve page {ns}.{c}", True, [("lefttosolve.com", f"https://lefttosolve.com/p/{ns}.{c}", pr.group(1))] if pr else [])
            else:
                record(f"lefttosolve page {ns}.{c}", True, [], "page missing or unreachable: " + page[:80])
            ok, h = gh_search("code", f'"{c}" language:lean')
            if ok:
                h = [x for x in h if not x[0].startswith(FC_REPO)]
            record(f"GitHub code {c} (FC excluded; open the files: many just copy the statement)", ok, h)
    if a.name:
        nm = a.name
        ok, h = gh_search("issues", f'repo:leanprover-community/mathlib4 is:pr "{nm}"')
        record(f"Mathlib PRs {nm}", ok, h)
        ok, h = gh_search("code", f'repo:leanprover-community/mathlib4 "{nm}"')
        record(f"Mathlib code {nm}", ok, h)
        ok, h = gh_search("code", f'"{nm}" language:lean')
        record(f"GitHub code {nm}", ok, h)
        ok, h = gh_search("issues", f'repo:{LTS_REPO} "{nm}"')
        record(f"lefttosolve {nm}", ok, h)

    verdict = "DOUBTFUL" if errors else ("NOT FREE (to be read)" if found else "FREE (automatic checks)")
    title = f"{a.number or ''} {a.statement or ''} {a.name or ''}".strip()
    report = dict(subject=title, date=today, verdict=verdict, errors=errors, with_results=found, checks=checks)
    md = [f"# Freedom check: {title}", f"Date: {today}  ", f"**Verdict: {verdict}**", ""]
    md.append("Limits: search hits must be opened by hand (copies of the statement with sorry are false positives); "
              "arXiv, Zenodo, personal repositories, the erdosproblems forum and Zulip are not covered: "
              "always add a web search by title and object name.")
    md.append("")
    for c in checks:
        state = "ERROR" if not c["ok"] else (f'{len(c["results"])} results' if c["results"] else "no results")
        md.append(f'- **{c["check"]}**: {state}' + (f' ({c["note"]})' if c["note"] else ""))
        for r in c["results"][:15]:
            md.append(f"    - {r[0]} {r[1]} {r[2]}".rstrip())
    text = "\n".join(md) + "\n"
    print(text)
    if not a.no_write:
        d = os.path.join(OUT_DIR, "freedom")
        os.makedirs(d, exist_ok=True)
        base = re.sub(r"[^A-Za-z0-9_.-]+", "_", title) + "_" + today
        open(os.path.join(d, base + ".md"), "w").write(text)
        json.dump(report, open(os.path.join(d, base + ".json"), "w"), indent=1, ensure_ascii=False)
        if found and not errors:
            os.makedirs(os.path.join(OUT_DIR, "discarded"), exist_ok=True)
            f = os.path.join(OUT_DIR, "discarded", today + "-auto.md")
            new = not os.path.exists(f)
            with open(f, "a") as fh:
                if new:
                    fh.write(f"# Automatic discards {today}\n\n| Subject | Checks with results | Report |\n|---|---|---|\n")
                fh.write(f"| {title} | {', '.join(found)} | freedom/{base}.md |\n")
    sys.exit(0 if verdict.startswith("FREE") else 1)


if __name__ == "__main__":
    main()
