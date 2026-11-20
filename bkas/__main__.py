"""Console entry point for local basket generation."""

import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4
from zipfile import BadZipFile

from .docker import verify
from .format import validate_package
from .inputs import CaseError, Input
from .ollama import Ollama
from .pipeline import Build, write_json

PROJECT = Path(__file__).resolve().parents[1]


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="python3 -m bkas")
    sub = cli.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="показать входные файлы и их роли")
    build = sub.add_parser("build", help="собрать один кейс в девять этапов и проверить его")
    for command in (inspect, build):
        command.add_argument("input", type=Path, help="каталог или ZIP")
        command.add_argument("--source", help="исходный подкаталог каталога или ZIP")
    build.add_argument("--metadata", type=Path, required=True, help="подтверждённые метаданные TOML")
    build.add_argument("--rules", action="append", default=[], type=Path)
    build.add_argument("--retry-from", type=Path, help="перегенерировать провалившиеся проверки того же кейса")
    build.add_argument("--runs", default=PROJECT / "runs", type=Path)
    build.add_argument("--model", default=Ollama.model)
    build.add_argument("--ollama", default=Ollama.url)
    build.add_argument("--num-ctx", type=int, default=Ollama.num_ctx)
    build.add_argument("--assemble-only", action="store_true", help="оставить непроверенного кандидата")
    validate = sub.add_parser("validate", help="проверить структуру БКАС 1.1")
    validate.add_argument("task", type=Path)
    test = sub.add_parser("verify", help="повторить прямую Docker-проверку сгенерированного пакета")
    test.add_argument("task", type=Path)
    test.add_argument("--evidence", required=True, type=Path)
    for command in (build, test):
        command.add_argument("--controls", type=Path, help="каталог заведомо неверных реализаций на языке кейса")
    return cli


def report(event: str, **fields) -> None:
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False))


def can_regroup(run_dir: Path, candidate: Path) -> bool:
    evidence = run_dir / "evidence"
    try:
        base = json.loads((evidence / "base.json").read_text(encoding="utf-8"))["outcomes"]
        oracle = json.loads((evidence / "oracle.json").read_text(encoding="utf-8"))["outcomes"]
        plan = json.loads((candidate / "tests/plan.json").read_text(encoding="utf-8"))
    except (OSError, KeyError, ValueError):
        return False
    if base.keys() != oracle.keys() or not all(value == "passed" for value in oracle.values()):
        return False
    observed = {name for name, value in base.items() if value == "passed"}
    failed = {name for name, value in base.items() if value.startswith("failed:")}
    return (
        len(observed) >= 1 and len(failed) >= 2 and len(observed | failed) == len(base)
        and observed != set(plan["pass_to_pass"])
    )


def build_case(args) -> None:
    if args.assemble_only and args.controls is not None:
        raise CaseError("--controls требует Docker-проверку")
    model = Ollama(args.model, args.ollama, args.num_ctx)
    retry_from = args.retry_from
    for attempt in (1, 2):
        run_dir = args.runs.resolve() / uuid4().hex
        with Input.open(args.input, args.source) as source:
            if source.archive is None and run_dir.is_relative_to(source.root.resolve()):
                raise CaseError("каталог запуска должен быть вне исходной папки")
            build = Build(source, run_dir, args.metadata, args.rules, model, retry_from=retry_from)
            print(f"run: {run_dir}", flush=True)
            candidate = build.run()
        if args.assemble_only:
            print(f"candidate: {candidate}")
            return
        try:
            verify(candidate, run_dir / "evidence", build.event, controls=args.controls)
        except (CaseError, OSError) as exc:
            reason = str(exc) if isinstance(exc, CaseError) else f"ошибка проверки ({type(exc).__name__})"
            build.event("verification_failed", reason=reason)
            write_json(run_dir / "status.json", {"status": "verification_failed", "reason": reason})
            if attempt == 1 and retry_from is None and can_regroup(run_dir, candidate):
                retry_from = run_dir
                build.event("regroup_retry_scheduled")
                continue
            raise CaseError(reason) from None
        ready = run_dir / "task"
        candidate.rename(ready)
        build.event("verified", task="task", evidence="evidence")
        write_json(run_dir / "status.json", {"status": "verified", "task": "task", "evidence": "evidence"})
        print(f"verified: {ready}")
        return


def main() -> int:
    if sys.version_info < (3, 12):
        print("bkas: требуется Python 3.12 или новее", file=sys.stderr)
        return 1
    args = parser().parse_args()
    try:
        if args.command == "inspect":
            with Input.open(args.input, args.source) as source:
                roles = source.identify()
                report("inspected", files=len(source.entries), task=roles.task, context=roles.context,
                       repository=roles.repository, rules=roles.rules, reference=roles.reference, reference_files=roles.reference_files)
        elif args.command == "validate":
            config = validate_package(args.task)
            report("structure_valid", task=config["task"]["name"])
        elif args.command == "verify":
            verify(args.task, args.evidence, report, controls=args.controls)
            report("verified", evidence=str(args.evidence.resolve()))
        else:
            build_case(args)
    except CaseError as exc:
        print(f"bkas: {exc}", file=sys.stderr)
        return 1
    except (BadZipFile, OSError, UnicodeError, OverflowError) as exc:
        print(f"bkas: ошибка входных файлов или окружения ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
