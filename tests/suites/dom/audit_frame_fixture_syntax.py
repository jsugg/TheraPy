"""Freeze existing fixture assertions, expected bindings, waits and timeout values.

Use --base SHA and --acorn /path/to/acorn/dist/acorn.mjs; Acorn 8.15.0.
Input/transport code may change; existing protected AST nodes may not disappear.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, cast

_JS = r"""
import {pathToFileURL} from 'node:url';
import {readFileSync} from 'node:fs';
const acorn=await import(pathToFileURL(process.argv[1]));
const clean=x=>JSON.parse(JSON.stringify(x,(k,v)=>['start','end','loc','raw'].includes(k)?undefined:v));
const serial=x=>JSON.stringify(clean(x));
const results=[];
for(const source of JSON.parse(readFileSync(0,'utf8'))){
 let tree;try{tree=acorn.parse(source,{ecmaVersion:'latest',sourceType:'module',allowAwaitOutsideFunction:true,allowReturnOutsideFunction:true});}
 catch(error){results.push({unparsed:true,relevant:/\b(assert|throw|expected|want)\b/.test(source)});continue;}
 const assertions=[],expected=[],waits=[];
 function visit(n,parent,guards=[]){
  if(!n||typeof n!=='object')return;
  if(n.type==='CallExpression'){
   const c=n.callee,name=c.type==='Identifier'?c.name:c.property?.name;
   if(name==='assert'||c.object?.name==='assert'||['fail','checkPcm','must','need'].includes(name)){
    assertions.push(serial({node:n,guards}));
   }
   if(['setTimeout','setInterval'].includes(name))waits.push(serial({name,delay:n.arguments[1]}));
   else if(/^(wait|waitFor|wait_for)/.test(name??''))waits.push(serial({name,args:n.arguments}));
  }
  if(n.type==='ThrowStatement'){
   assertions.push(serial({node:n,guards}));
  }
  if(n.type==='VariableDeclarator'&&/^_?(expected|want)(_|[A-Z]|$)/i.test(n.id?.name??''))expected.push(serial(n));
  if(n.type==='FunctionDeclaration'&&/^_?(expected|want)(_|[A-Z]|$)/i.test(n.id?.name??''))expected.push(serial(n));
  for(const [key,value]of Object.entries(n)){
   if(['start','end','loc','raw'].includes(key))continue;
   const next=n.type==='IfStatement'&&key!=='test'?[...guards,n.test]:guards;
   if(Array.isArray(value))for(const child of value)visit(child,n,next);
   else if(value&&typeof value==='object')visit(value,n,next);
  }
 }
 visit(tree,null);results.push({assertions,expected,waits});
}
process.stdout.write(JSON.stringify({version:acorn.version,results}));
"""


def dump(node: ast.AST) -> str:
    return ast.dump(node, include_attributes=False)


def python_parts(source: str) -> tuple[dict[str, list[str]], list[str]]:
    tree = ast.parse(source)
    assertions = [dump(n) for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    names: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Assert) and isinstance(n.test, ast.Compare):
            for rhs in n.test.comparators:
                names.update(x.id for x in ast.walk(rhs) if isinstance(x, ast.Name))
    expected: list[str] = []
    waits: list[str] = []
    scripts: list[str] = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(
                isinstance(t, ast.Name)
                and (
                    t.id in names
                    or re.match(r"^_?(expected|want)(_|[A-Z]|$)", t.id, re.I)
                )
                for t in targets
            ):
                expected.append(dump(cast(ast.expr, n.value)))
        if isinstance(n, ast.Call):
            name = (
                n.func.attr
                if isinstance(n.func, ast.Attribute)
                else n.func.id
                if isinstance(n.func, ast.Name)
                else ""
            )
            if name.startswith("wait_for") or name in {"sleep", "set_timeout"}:
                waits.append(dump(n))
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            if re.search(r"=>|\b(function|const|let|throw)\b", n.value):
                scripts.append(n.value)
    return {"assertions": assertions, "expected": expected, "waits": waits}, scripts


def missing[T](before: list[T], after: list[T]) -> list[T]:
    return list((Counter(before) - Counter(after)).elements())


def sha(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--acorn", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    rows: list[dict[str, Any]] = []
    failed = False
    controls: list[dict[str, Any]] = json.loads(
        subprocess.check_output(
            ["node", "--input-type=module", "-e", _JS, str(args.acorn.resolve())],
            input=json.dumps(
                [
                    "const expected=13; assert.equal(actual,expected);",
                    "const expected=12; assert.equal(actual,expected);",
                    'if(actual!==13){throw Error("cut");}',
                    'if(actual!==12){throw Error("cut");}',
                ]
            ),
            text=True,
        )
    )["results"]
    assert missing(controls[0]["expected"], controls[1]["expected"]), (
        "JS expected mutation escaped audit"
    )
    assert missing(controls[2]["assertions"], controls[3]["assertions"]), (
        "JS guard mutation escaped audit"
    )
    control_before, _ = python_parts(
        'EXPECTED = {"value": 13}\nassert actual == EXPECTED\n'
    )
    control_after, _ = python_parts(
        'EXPECTED = {"value": 12}\nassert actual == EXPECTED\n'
    )
    assert missing(control_before["expected"], control_after["expected"]), (
        "expected-value mutation escaped audit"
    )
    changed, _ = python_parts("assert actual == 12\n")
    original, _ = python_parts("assert actual == 13\n")
    assert missing(original["assertions"], changed["assertions"]), (
        "assertion mutation escaped audit"
    )
    for file in args.files:
        blob = subprocess.run(
            ["git", "show", f"{args.base}:{file.as_posix()}"],
            capture_output=True,
            text=True,
        )
        added = blob.returncode != 0
        if added:
            subprocess.check_call(["git", "cat-file", "-e", f"{args.base}^{{commit}}"])
            assert file.exists(), f"missing fixture: {file}"
            assert (
                "does not exist" in blob.stderr
                or "exists on disk, but not in" in blob.stderr
            ), blob.stderr
        before = "" if added else blob.stdout
        after = file.read_text()
        if file.suffix == ".py":
            pb, sb = python_parts(before)
            pa, sa = python_parts(after)
        else:
            pb = pa = {key: list[str]() for key in ["assertions", "expected", "waits"]}
            sb = [before]
            sa = [after]
        parsed: dict[str, Any] = json.loads(
            subprocess.check_output(
                ["node", "--input-type=module", "-e", _JS, str(args.acorn.resolve())],
                input=json.dumps(sb + sa),
                text=True,
            )
        )
        jb: list[dict[str, Any]] = parsed["results"][: len(sb)]
        ja: list[dict[str, Any]] = parsed["results"][len(sb) :]
        checks: dict[str, dict[str, Any]] = {}
        for key in ["assertions", "expected", "waits"]:
            old: list[Any] = pb[key] + [v for r in jb for v in r.get(key, [])]
            new: list[Any] = pa[key] + [v for r in ja for v in r.get(key, [])]
            removed = missing(old, new)
            checks[key] = {
                "before": len(old),
                "after": len(new),
                "removedOrChanged": len(removed),
                "beforeSha256": sha(old),
                "missingSha256": [sha(v) for v in removed],
            }
            failed |= bool(removed)
        # Incomplete source anchors are input data; an existing assertion/expected fragment may not change.
        ub = [
            s
            for s, r in zip(sb, jb, strict=True)
            if r.get("unparsed") and r.get("relevant")
        ]
        ua = [
            s
            for s, r in zip(sa, ja, strict=True)
            if r.get("unparsed") and r.get("relevant")
        ]
        unparsed = missing(ub, ua)
        failed |= bool(unparsed)
        rows.append(
            {
                "file": file.as_posix(),
                "newFixtureFile": added,
                "acorn": parsed["version"],
                "checks": checks,
                "changedUnparsedRelevantFragments": len(unparsed),
                "beforeFileSha256": hashlib.sha256(before.encode()).hexdigest(),
                "afterFileSha256": hashlib.sha256(after.encode()).hexdigest(),
            }
        )
    result: dict[str, Any] = {"base": args.base, "verdict": "FAIL" if failed else "PASS", "files": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "verdict": result["verdict"],
                "files": len(rows),
                "changed": sum(
                    sum(c["removedOrChanged"] for c in r["checks"].values())
                    + r["changedUnparsedRelevantFragments"]
                    for r in rows
                ),
            }
        )
    )
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
