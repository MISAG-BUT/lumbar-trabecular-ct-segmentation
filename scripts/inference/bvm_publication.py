"""Atomically expose a complete prediction directory without replacing a result."""

import argparse
import ctypes
import errno
import os
import tempfile
from pathlib import Path


def rename_noreplace(pending, target):
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise OSError(errno.ENOSYS, "renameat2 is unavailable")
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(-100, os.fsencode(pending), -100, os.fsencode(target), 1) != 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), str(target))


def publish(pending, target):
    """Publish using a native no-replace rename or a no-replace directory symlink."""
    if pending.is_symlink() or not pending.is_dir():
        raise ValueError(f"Publication source must be a complete directory: {pending}")
    try:
        rename_noreplace(pending, target)
    except OSError as exc:
        if exc.errno not in {errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP}:
            raise
        # The target entry itself is created atomically by the server.
        # Keep the completed attempt directory permanently when using this path.
        relative = os.path.relpath(pending, target.parent)
        target.symlink_to(relative, target_is_directory=True)
        return "symlink"
    return "renameat2"


def publication_probe(output):
    with tempfile.TemporaryDirectory(prefix=".publication-probe-", dir=output) as probe:
        root = Path(probe)
        pending = root / ".jobs" / "attempt" / "publication"
        pending.mkdir(parents=True)
        (pending / "marker").write_text("complete", encoding="ascii")
        final = root / "pred_probe"
        final.mkdir()
        try:
            publish(pending, final)
        except FileExistsError:
            pass
        else:
            raise RuntimeError("Publication replaced an existing result")
        if list(final.iterdir()):
            raise RuntimeError("Publication modified an existing result")
        final.rmdir()
        method = publish(pending, final)
        if (final / "marker").read_text(encoding="ascii") != "complete":
            raise RuntimeError("Published directory is incomplete")
        return method


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True, metavar="OUTPUT_ROOT")
    args = parser.parse_args()
    print(f"Publication probe passed: {publication_probe(args.probe)}")


if __name__ == "__main__":
    main()
