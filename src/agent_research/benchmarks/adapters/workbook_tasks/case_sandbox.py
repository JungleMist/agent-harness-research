"""Limit a submitted script to the runtime, current input and its output directory."""
import ctypes
import errno
import os
from pathlib import Path
import resource
import sys


def restrict(work: Path, uid: int):
    # Linux Landlock uapi on x86_64/aarch64. Fall back to UID/rlimit isolation
    # when the kernel lacks Landlock ABI 3 (for example Linux 5.4).
    libc = ctypes.CDLL(None, use_errno=True)
    ctypes.set_errno(0)
    abi = libc.syscall(444, 0, 0, 1)
    probe_errno = ctypes.get_errno()
    if abi < 0 and probe_errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
        raise OSError(probe_errno, "Landlock ABI probe failed")

    def check(rc):
        if rc < 0:
            raise OSError(ctypes.get_errno(), "Submission isolation setup failed")
        return rc

    check(libc.prctl(38, 1, 0, 0, 0))  # PR_SET_NO_NEW_PRIVS
    if abi >= 3:

        rights = (1 << 15) - 1
        read = (1 << 0) | (1 << 2) | (1 << 3)
        ruleset = check(libc.syscall(444, ctypes.byref(ctypes.c_uint64(rights)), 8, 0))

        class PathRule(ctypes.Structure):
            _pack_ = 1
            _fields_ = [("allowed_access", ctypes.c_uint64), ("parent_fd", ctypes.c_int32)]

        for path, allowed in [("/usr", read), ("/lib", read), ("/lib64", read), ("/etc", read),
                              (str(work), read), (str(work / "out"), rights),
                              ("/dev/null", 6), ("/dev/urandom", 4)]:
            if os.path.exists(path):
                fd = os.open(path, os.O_PATH)
                check(libc.syscall(445, ruleset, 1, ctypes.byref(PathRule(allowed, fd)), 0))
                os.close(fd)
        check(libc.syscall(446, ruleset, 0))
        os.close(ruleset)
    else:
        reason = f"errno {probe_errno}" if abi < 0 else f"ABI {abi}"
        print(f"Landlock unavailable ({reason}); falling back to UID/rlimit isolation",
              file=sys.stderr, flush=True)
    os.setgroups([])
    os.setgid(uid)
    os.setuid(uid)
    resource.setrlimit(resource.RLIMIT_FSIZE, (128 << 20, 128 << 20))
    resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
