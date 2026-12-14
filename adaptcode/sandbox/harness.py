"""In-container runner. Mirrors DS-1000's execution.check_correctness: the test program
(read from stdin) is exec'd with fresh globals inside a temporary working directory,
under a SIGALRM time limit. Exit code 0 = passed. On failure the traceback goes to stderr.
"""
import os
import signal
import sys
import tempfile
import traceback

TIMEOUT = float(os.environ.get("ADAPTCODE_TIMEOUT", "120"))


class TimeoutException(Exception):
    pass


def _alarm(signum, frame):
    raise TimeoutException("Timed out!")


def main() -> int:
    program = sys.stdin.read()
    workdir = tempfile.mkdtemp(dir="/tmp")
    os.chdir(workdir)
    signal.signal(signal.SIGALRM, _alarm)
    signal.setitimer(signal.ITIMER_REAL, TIMEOUT)
    try:
        exec(compile(program, "<test_program>", "exec"), {})
    except TimeoutException:
        sys.stderr.write("ADAPTCODE_TIMEOUT\n")
        return 3
    except BaseException:
        traceback.print_exc()
        return 1
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    return 0


if __name__ == "__main__":
    sys.stdout.flush()
    sys.exit(main())
