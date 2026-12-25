"""Trusted verifier entry point. Copied into the generated tests directory."""

from pathlib import Path
import json
import os
import secrets
import signal
import subprocess
import sys
from tempfile import mkdtemp
from time import monotonic

TESTS = Path("/tests")
LOGS = Path("/logs/verifier")
CHECK_TIMEOUT = 15
CHECK_UID = CHECK_GID = 65534

# The controller reads the result envelope and owns both the progress and reward
# files. In-process Python checks and the imported module share a trust boundary.
CHECK_PROCESS = """
import json
import subprocess
import sys

nonce, code = json.load(sys.stdin)
sys.path.insert(0, '/app')
detail = ''
try:
    exec(compile(code, '<bkas check>', 'exec'), {'__name__': '__main__'})
except (AssertionError, NotImplementedError) as exc:
    outcome = 'failed:' + type(exc).__name__
    detail = str(exc)
except subprocess.TimeoutExpired as exc:
    outcome = 'error:timeout'
    detail = str(exc)
except Exception as exc:
    outcome = 'error:' + type(exc).__name__
    detail = str(exc)
else:
    outcome = 'passed'
print(nonce + ' ' + json.dumps([outcome, detail[-1500:]]))
"""


def run_check(path: Path) -> tuple[str, str]:
    nonce = secrets.token_hex(16)
    payload = json.dumps([nonce, path.read_text(encoding="utf-8")])
    env = {key: value for key, value in os.environ.items() if key not in {"PYTHONPATH", "PYTHONHOME"}}
    workdir = mkdtemp(prefix="bkas-check-")
    os.chown(workdir, CHECK_UID, CHECK_GID)
    env.update(HOME=workdir, TMPDIR=workdir)
    result = execute_check(payload, nonce, env)
    try:
        # The workspace owner can delete its own files. The controller does
        # not require capabilities to override filesystem access controls.
        subprocess.run(
            [sys.executable, "-I", "-B", "-c",
             "import shutil, sys; shutil.rmtree(sys.argv[1])", workdir],
            check=True, capture_output=True, timeout=5,
            user=CHECK_UID, group=CHECK_GID, extra_groups=[],
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return "error:cleanup", str(exc)[-1500:]
    return result


def execute_check(payload: str, nonce: str, env: dict) -> tuple[str, str]:
    try:
        with subprocess.Popen(
            [sys.executable, "-I", "-B", "-c", CHECK_PROCESS],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            encoding="utf-8", errors="replace", cwd="/app", env=env, start_new_session=True,
            user=CHECK_UID, group=CHECK_GID, extra_groups=[],
        ) as check:
            try:
                stdout, stderr = check.communicate(payload, timeout=CHECK_TIMEOUT)
            except subprocess.TimeoutExpired:
                return "error:timeout", f"check exceeded {CHECK_TIMEOUT}s"
            finally:
                try:
                    os.killpg(check.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
    except OSError as exc:
        return "error:startup", str(exc)[-1500:]
    lines = stdout.splitlines()
    prefix = nonce + " "
    if check.returncode or not lines or not lines[-1].startswith(prefix):
        return "error:incomplete", stderr[-1500:]
    try:
        outcome, detail = json.loads(lines[-1].removeprefix(prefix))
    except (TypeError, ValueError):
        return "error:protocol", stderr[-1500:]
    return outcome, detail


def report(name: str, data: object) -> None:
    temporary = LOGS / f"{name}.tmp"
    temporary.write_text(json.dumps(data) + "\n", encoding="utf-8")
    temporary.replace(LOGS / name)


def main() -> None:
    if os.geteuid() != 0:
        raise SystemExit("the verifier requires a root controller to drop test-process privileges")
    plan = json.loads((TESTS / "plan.json").read_text(encoding="utf-8"))
    outcomes = {}
    diagnostics = {}
    report("outcomes.json", outcomes)
    for name in plan["fail_to_pass"] + plan["pass_to_pass"]:
        report("progress.json", {"current_check": name, "checks": diagnostics})
        started = monotonic()
        outcome, detail = run_check(TESTS / "checks" / f"{name}.py")
        outcomes[name] = outcome
        diagnostics[name] = {"duration_sec": round(monotonic() - started, 3), "detail": detail}
        report("outcomes.json", outcomes)
        if outcome == "error:cleanup":
            break
    report("progress.json", {"current_check": None, "checks": diagnostics})
    if outcomes and all(outcome == "passed" for outcome in outcomes.values()):
        (LOGS / "reward.txt").write_text("1\n", encoding="utf-8")


if __name__ == "__main__":
    main()
