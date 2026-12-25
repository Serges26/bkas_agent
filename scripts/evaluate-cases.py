#!/usr/bin/env python3
"""Measure independent BKAS inputs using the real local Ollama and Docker."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


PROJECT = Path(__file__).resolve().parents[1]


def execute(args: list[str], output: Path, timeout: int) -> tuple[int, str]:
    with output.open("w+", encoding="utf-8") as log:
        try:
            status = subprocess.run(
                [sys.executable, "-m", "bkas", *args], cwd=PROJECT, stdout=log,
                stderr=subprocess.STDOUT, timeout=timeout, check=False,
            ).returncode
        except subprocess.TimeoutExpired:
            log.write("\nCase exceeded the harness time limit.\n")
            status = 124
        log.seek(0)
        return status, log.read()


def read_report(path: Path) -> dict:
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return report if isinstance(report, dict) else {}


def run_case(item: dict, source: Path, output: Path, args) -> dict:
    def reference(key: str) -> str:
        value = item[key]
        if not isinstance(value, str) or not value:
            raise ValueError(f"{key}: ожидается путь")
        return str((source / value).resolve())

    build = ["build", reference("input"), "--model", args.model, "--runs", str(output / "runs")]
    if "source" in item:
        build.extend(("--source", item["source"]))
    for key in ("metadata", "controls"):
        if key in item:
            build.extend((f"--{key}", reference(key)))
    if args.require_controls:
        build.append("--require-controls")
    build_exit, transcript = execute(build, output / "build.log", args.timeout)
    run = next((Path(line[5:]) for line in reversed(transcript.splitlines()) if line.startswith("run: ")), None)
    if run is None:
        return {"build_exit": build_exit, "status": "no_run"}
    status = read_report(run / "status.json")
    manifest = read_report(run / "run-manifest.json")
    result = {
        "build_exit": build_exit, "run": str(run), "status": status.get("status", "interrupted"),
        "stage": status.get("stage"), "reason": status.get("reason"),
        "kind": manifest.get("task_kind"), "language": manifest.get("source_language"),
    }
    package = run / "task.zip"
    if build_exit or status.get("status") != "verified" or not package.is_file():
        return result
    evidence = output / "zip-evidence"
    verify = ["verify", str(package), "--evidence", str(evidence)]
    if "controls" in item:
        verify.extend(("--controls", reference("controls")))
    if args.require_controls:
        verify.append("--require-controls")
    result["verify_exit"], _ = execute(verify, output / "verify.log", args.timeout)
    result["archive_sha256"] = manifest.get("archive_sha256")
    result["verification_scope"] = status.get("verification_scope")
    controls = read_report(evidence / "controls.json")
    result["controls"] = {
        name: {key: report.get(key) for key in ("reward", "status", "outcomes")}
        for name, report in controls.items() if isinstance(report, dict)
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help='JSON массив объектов с полем "input"')
    parser.add_argument("--output", type=Path, required=True, help="новый каталог измерений")
    parser.add_argument("--model", default="bkas-qwen35-9b:latest")
    parser.add_argument("--timeout", type=int, default=5400, help="лимит в секундах на вызов CLI")
    parser.add_argument("--require-controls", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    try:
        cases = json.loads(args.manifest.read_text(encoding="utf-8"))
        if not isinstance(cases, list) or not cases or any(
            not isinstance(item, dict) or set(item) - {"input", "source", "metadata", "controls", "label"}
            or not isinstance(item.get("input"), str)
            or any(not isinstance(value, str) or not value.strip() for value in item.values()) for item in cases
        ):
            raise ValueError("манифест должен содержать непустой список кейсов с путями")
        if args.timeout <= 0:
            raise ValueError("таймаут должен быть положительным")
        args.output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    report = {"backend": "ollama+docker", "model": args.model, "cases": []}
    for index, item in enumerate(cases, 1):
        output = args.output / f"{index:04d}"
        output.mkdir()
        result = run_case(item, args.manifest.resolve().parent, output, args)
        report["cases"].append({"label": item.get("label", item["input"]), **result})
        report["total"] = len(cases)
        report["verified_from_zip"] = sum(row.get("verify_exit") == 0 for row in report["cases"])
        temporary = args.output / "summary.tmp"
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(args.output / "summary.json")
        print(f"{index}/{len(cases)} {report['cases'][-1]['label']} {result['status']}", flush=True)
    return 0 if report["verified_from_zip"] == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
