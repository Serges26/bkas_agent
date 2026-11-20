"""Trusted verifier entry point. Copied into the generated tests directory."""

from pathlib import Path
import json
import os
import secrets
import subprocess
import sys

TESTS = Path("/tests")
LOGS = Path("/logs/verifier")
CHECK_TIMEOUT = 15

# Every check runs in a new process under an unprivileged user. The last line
# distinguishes a completed check from a premature interpreter exit.
CHECK_PROCESS = """
import json
import sys

nonce, code = json.load(sys.stdin)
sys.path.insert(0, '/app')
try:
    exec(compile(code, '<bkas check>', 'exec'), {'__name__': '__main__'})
except (ImportError, SyntaxError, OSError) as exc:
    outcome = 'error:' + type(exc).__name__
except Exception as exc:
    outcome = 'failed:' + type(exc).__name__
else:
    outcome = 'passed'
print(nonce + ' ' + outcome)
"""


def run_check(path: Path) -> str:
    nonce = secrets.token_hex(16)
    try:
        check = subprocess.run(
            [sys.executable, "-I", "-B", "-c", CHECK_PROCESS],
            input=json.dumps([nonce, path.read_text(encoding="utf-8")]),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=CHECK_TIMEOUT,
            cwd="/app",
            env={"HOME": "/tmp", "PATH": "/usr/local/bin:/usr/bin:/bin"},
            user=65534,
            group=65534,
            extra_groups=[],
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "error:timeout"
    except OSError:
        return "error:startup"
    lines = check.stdout.splitlines()
    prefix = nonce + " "
    if check.returncode or not lines or not lines[-1].startswith(prefix):
        return "error:incomplete"
    return lines[-1].removeprefix(prefix)


def main() -> None:
    if os.geteuid() != 0:
        raise SystemExit("the verifier requires a root controller to drop test-process privileges")
    plan = json.loads((TESTS / "plan.json").read_text(encoding="utf-8"))
    outcomes = {
        name: run_check(TESTS / "checks" / f"{name}.py")
        for name in plan["fail_to_pass"] + plan["pass_to_pass"]
    }
    (LOGS / "outcomes.json").write_text(json.dumps(outcomes) + "\n", encoding="utf-8")
    if outcomes and all(outcome == "passed" for outcome in outcomes.values()):
        (LOGS / "reward.txt").write_text("1\n", encoding="utf-8")


if __name__ == "__main__":
    main()
