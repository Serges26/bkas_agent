"""Console entry point for local basket generation."""

import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4
from zipfile import BadZipFile

from .archive import open_package, write_package_zip
from .docker import repair_measurements, verify
from .format import package_snapshot, validate_output_package
from .inputs import CaseError, Input
from .ollama import Ollama
from .pipeline import MAX_ATTEMPTS, Build
from .provenance import control_snapshot, file_digest, write_json

PROJECT = Path(__file__).resolve().parents[1]


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(
        prog="python3.12 -m bkas",
        epilog="Для полной сборки можно передать путь к ZIP сразу, без команды build.",
    )
    sub = cli.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect", help="показать входные файлы и их роли")
    analyze = sub.add_parser("analyze", help="изучить исходный кейс и применимые инструкции (шаги 1–2)")
    analyze.add_argument("--write-instruction", action="store_true", help="выполнить также шаг 3 и записать instruction.md")
    analyze.add_argument("--prepare-repository", action="store_true", help="выполнить шаги 1–4 и подготовить environment/repo")
    build = sub.add_parser("build", help="собрать один кейс в девять этапов и проверить его")
    for command in (inspect, analyze, build):
        command.add_argument("input", type=Path, help="каталог или ZIP")
        command.add_argument("--source", help="исходный подкаталог каталога или ZIP")
    for command in (analyze, build):
        command.add_argument("--rules", action="append", default=[], type=Path)
        command.add_argument("--runs", default=PROJECT / "runs", type=Path)
        command.add_argument("--model", default=Ollama.model)
        command.add_argument("--ollama", default=Ollama.url)
        command.add_argument("--num-ctx", type=int, help="фиксированный размер контекста Ollama")
        command.add_argument("--debug", action="store_true", help="сохранять полные ответы модели и подробные отчёты")
    build.add_argument("--metadata", type=Path, help="заменить метаданные из кейса внешним TOML")
    build.add_argument("--retry-from", type=Path, help="продолжить шаг 5 или исправить проверки после Docker-прогона")
    build.add_argument("--assemble-only", action="store_true", help="оставить непроверенного кандидата")
    validate = sub.add_parser("validate", help="проверить структуру БКАС 1.1")
    validate.add_argument("task", type=Path, help="каталог корзины или task.zip")
    test = sub.add_parser("verify", help="повторить прямую Docker-проверку сгенерированного пакета")
    test.add_argument("task", type=Path, help="каталог корзины или task.zip")
    test.add_argument("--evidence", required=True, type=Path)
    for command in (build, test):
        command.add_argument("--controls", type=Path, help="каталог контрольных вариантов решения")
        command.add_argument("--require-controls", action="store_true", help="требовать независимые контрольные варианты")
    return cli


def report(event: str, **fields) -> None:
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False))


def can_retry_checks(run_dir: Path, candidate: Path, *, digests: dict | None = None) -> bool:
    evidence = run_dir / "evidence"
    try:
        plan = json.loads((candidate / "tests/plan.json").read_text(encoding="utf-8"))
        if (
            not isinstance(plan, dict) or set(plan) != {"fail_to_pass", "pass_to_pass"}
            or any(not isinstance(names, list) or not all(isinstance(name, str) for name in names) for names in plan.values())
        ):
            return False
        measurements = repair_measurements(evidence, plan, digests=digests)
    except (OSError, KeyError, ValueError, TypeError):
        return False
    base, oracle = measurements["base"], measurements["oracle"]
    if any(value != "passed" for value in oracle.values()):
        return True
    observed = {name for name, value in base.items() if value == "passed"}
    failed = {name for name, value in base.items() if value.startswith("failed:")}
    return (
        len(failed) >= 2 and len(observed | failed) == len(base)
        and observed != set(plan["pass_to_pass"])
    )


def require_control_matrix(evidence: Path) -> None:
    try:
        counts = json.loads((evidence / "verification.json").read_text(encoding="utf-8"))["controls"]
        if counts["positive"] > 0 and counts["negative"] > 0:
            return
    except (OSError, KeyError, TypeError, ValueError):
        pass
    raise CaseError("для приёмки нужны успешно измеренные корректный и ошибочный контрольные варианты")


def process_case(args) -> None:
    analysis_only = args.command == "analyze"
    if not analysis_only and args.assemble_only and args.controls is not None:
        raise CaseError("--controls требует Docker-проверку")
    model = Ollama(
        args.model, args.ollama, Ollama.num_ctx if args.num_ctx is None else args.num_ctx,
        grow_analysis_context=args.num_ctx is None,
    )
    if not analysis_only and args.require_controls and (args.assemble_only or not args.controls):
        raise CaseError("--require-controls требует --controls и полную Docker-проверку")
    metadata = None if analysis_only else args.metadata
    retry_from = None if analysis_only else args.retry_from
    for attempt in range(1, MAX_ATTEMPTS + 1):
        run_dir = args.runs.resolve() / uuid4().hex
        with Input.open(args.input, args.source) as source:
            if source.archive is None and run_dir.is_relative_to(source.root.resolve()):
                raise CaseError("каталог запуска должен быть вне исходной папки")
            build = Build(source, run_dir, metadata, args.rules, model, retry_from=retry_from, debug=args.debug)
            print(f"run: {run_dir}", flush=True)
            write_instruction = analysis_only and args.write_instruction
            prepare_repository = analysis_only and args.prepare_repository
            output = build.run(
                analysis_only=analysis_only, write_instruction=write_instruction, prepare_repository=prepare_repository,
            )
        if analysis_only:
            if prepare_repository:
                print(f"repository: {output / 'candidate/environment/repo'}")
            elif write_instruction:
                print(f"instruction: {output / 'candidate/instruction.md'}")
            else:
                print(f"analyzed: {output}")
            return
        candidate = output
        if args.assemble_only:
            print(f"candidate: {candidate}")
            return
        def verification_event(event, **fields):
            build.event(event, **fields)
            if event == "docker_image_built":
                build.update_run_manifest(docker_image=fields.get("image"))

        try:
            build.update_run_manifest(controls=control_snapshot(args.controls))
            verify(candidate, run_dir / "evidence", verification_event, controls=args.controls,
                   trace=run_dir / "test-trace.json")
            if args.require_controls:
                require_control_matrix(run_dir / "evidence")
        except (CaseError, OSError) as exc:
            reason = str(exc) if isinstance(exc, CaseError) else f"ошибка проверки ({type(exc).__name__})"
            code = getattr(exc, "code", "verifier_rejected")
            build.event("verification_failed", code=code, reason=reason)
            try:
                digests = {mode: file_digest(run_dir / "evidence" / f"{mode}.json") for mode in ("base", "oracle")}
            except OSError:
                digests = {}
            write_json(run_dir / "status.json", {
                "status": "verification_failed", "code": code, "reason": reason, "trial_sha256": digests,
            })
            if (
                attempt < MAX_ATTEMPTS and digests and can_retry_checks(run_dir, candidate, digests=digests)
                and (build.model_identity["backend"] != "ollama" or build.model_identity["digest"])
            ):
                retry_from = run_dir
                build.event("check_retry_scheduled", attempt=attempt, next_attempt=attempt + 1, reason=reason)
                continue
            raise CaseError(reason) from None
        if not build.coverage_confirmed():
            reason = "Docker подтвердил исходы, аудит покрытия остался незавершённым или изменён"
            build.event("coverage_unverified", reason=reason)
            write_json(run_dir / "status.json", {"status": "coverage_unverified", "reason": reason})
            raise CaseError(reason)
        ready = run_dir / "task"
        archive = run_dir / "task.zip"
        try:
            manifest = json.loads((run_dir / "run-manifest.json").read_text(encoding="utf-8"))
            if package_snapshot(candidate) != manifest.get("candidate"):
                raise CaseError("состав кандидата изменился после сборки, нужна повторная проверка")
            candidate.rename(ready)
            write_package_zip(ready, archive)
            build.update_run_manifest(archive_sha256=file_digest(archive))
        except (BadZipFile, OSError, RuntimeError, ValueError) as exc:
            if archive.is_file():
                archive.unlink()
            reason = str(exc) if isinstance(exc, CaseError) else f"не удалось создать task.zip ({type(exc).__name__})"
            build.event("archive_failed", code="publication_failed", reason=reason)
            write_json(run_dir / "status.json", {
                "status": "archive_failed", "code": "publication_failed",
                "task": ready.name if ready.exists() else candidate.name, "reason": reason,
            })
            raise CaseError(reason) from None
        artifacts = {
            "task": ready.name, "archive": archive.name, "evidence": "evidence",
            "verification_scope": "controls" if args.controls is not None else "base_oracle",
        }
        build.event("verified", **artifacts)
        write_json(run_dir / "status.json", {"status": "verified", **artifacts})
        print(f"verified: {ready}")
        print(f"archive: {archive}")
        return


def main() -> int:
    if sys.version_info < (3, 12):
        print("bkas: требуется Python 3.12 или новее", file=sys.stderr)
        return 1
    argv = sys.argv[1:]
    if argv and not argv[0].startswith("-") and argv[0].lower().endswith(".zip"):
        argv = ["build", *argv]
    args = parser().parse_args(argv)
    try:
        if args.command == "inspect":
            with Input.open(args.input, args.source) as source:
                roles = source.identify()
                report(
                    "inspected", files=len(source.entries), task=roles.task, context=roles.context,
                    repository=roles.repository, rules=roles.rules, reference=roles.reference,
                    reference_files=roles.reference_files, metadata=roles.metadata, solution_script=roles.solution_script,
                )
        elif args.command == "validate":
            with open_package(args.task) as package:
                config = validate_output_package(package)
            report("structure_valid", task=config["task"]["name"])
        elif args.command == "verify":
            if args.require_controls and not args.controls:
                raise CaseError("--require-controls требует --controls")
            with open_package(args.task) as package:
                verify(package, args.evidence, report, controls=args.controls)
            if args.require_controls:
                require_control_matrix(args.evidence)
            report("verified", evidence=str(args.evidence.resolve()),
                   verification_scope="controls" if args.controls is not None else "base_oracle")
        else:
            process_case(args)
    except KeyboardInterrupt:
        print("bkas: прервано пользователем", file=sys.stderr)
        return 130
    except CaseError as exc:
        print(f"bkas: {exc}", file=sys.stderr)
        return 1
    except (BadZipFile, OSError, UnicodeError, OverflowError) as exc:
        print(f"bkas: ошибка входных файлов или окружения ({type(exc).__name__})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
