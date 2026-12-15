"""What the exit status of a program the sweep runs says about whether it may have acted."""

import signal

TIMED_OUT = 124


def stopped(returncode: int) -> str:
    """How ``returncode`` says that the program was stopped before it answered, or "".

    subprocess reports a program that a signal ended as minus the signal's number. A wrapper,
    such as a shell script or a container runtime, exits 128 plus the signal's number when a
    signal ends the program it runs, and timeout(1) exits 124 when its time limit ends it. A
    program stopped in any of these ways may have acted before it was stopped, so none of them
    says that it did not act.
    """
    if returncode < 0:
        return "was stopped by signal %d before it answered" % -returncode
    if 0 < returncode - 128 < signal.NSIG:
        return ("exited %d, which a wrapper reports when signal %d stops the program it runs"
                % (returncode, returncode - 128))
    if returncode == TIMED_OUT:
        return ("exited %d, which timeout(1) reports when its time limit stops the program it "
                "runs" % TIMED_OUT)
    return ""
