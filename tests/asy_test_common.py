"""Shared helpers for the standalone Asymptote test scripts in tests/.

Those scripts are run directly (``python3 tests/test_foo.py``) with this
directory on ``sys.path``, so code that more than one of them needs lives here
rather than being repeated in each.
"""

import argparse
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import textwrap
from typing import Any, Mapping, Optional, Sequence, Tuple

# Annotations are written in the 3.7-compatible spelling (see py-version in
# .pylintrc): typing aliases rather than builtin generics (3.9) or PEP 604
# unions (3.10), so they stay valid at runtime on the oldest interpreter.

# One directory up from this file is the asymptote source root.
SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_ASY = os.path.join(SCRIPT_DIR, "asy")
DEFAULT_BASE_DIR = os.path.join(SCRIPT_DIR, "base")


def add_asy_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the --asy and --asy-base-dir options used by the test scripts."""
    parser.add_argument(
        "--asy",
        default=DEFAULT_ASY,
        help="path to the asy executable (default: %(default)s)",
    )
    parser.add_argument(
        "--asy-base-dir",
        default=DEFAULT_BASE_DIR,
        help="path to the asy base/sysdir (default: %(default)s)",
    )


def run_asy(
    asy: str,
    base_dir: str,
    code: str,
    extra_args: Sequence[str] = (),
) -> Tuple[str, int]:
    """Write *code* to a temporary .asy file and run asy on it.

    Returns a (stderr, returncode) pair.  Any *extra_args* are inserted into
    the command line between ``-q`` and ``-sysdir``.
    """
    fd, tmpfile = tempfile.mkstemp(suffix=".asy")
    try:
        # The Asy snippets are embedded in Python triple-quoted strings, which
        # inherit Python indentation; dedent them so the .asy files read cleanly.
        with os.fdopen(fd, "w") as f:
            f.write(textwrap.dedent(code).lstrip("\n"))
        result = subprocess.run(
            [asy, "-q", *extra_args, "-sysdir", base_dir, tmpfile],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
            check=False,
        )
        return result.stderr, result.returncode
    finally:
        os.unlink(tmpfile)


# Staging and build inspection.


def copytree_writable(src: str, dst: str, **kwargs: Any) -> None:
    """shutil.copytree, then give the owner write permission on every copied
    directory.  copytree copies directory modes, so a read-only source (an
    installed or Nix-store base/) would yield a copy whose contents rmtree
    cannot delete -- and ignore_errors would hide that."""
    shutil.copytree(src, dst, **kwargs)
    for dirpath, _, _ in os.walk(dst):
        mode = os.stat(dirpath).st_mode
        if not mode & stat.S_IWUSR:
            os.chmod(dirpath, stat.S_IMODE(mode) | stat.S_IWUSR)


# Shared libraries a deployment bundles *beside* the executable, by platform.
# Carrying its own runtime this way is part of what "relocatable" means, so they
# are staged with the binary: otherwise the copy is not the deployment shape the
# matrix claims to test, and on Windows it does not start at all (0xC0000135,
# before main()).  macOS lists both suffixes since dyld loads either; everything
# else takes the ELF .so default, FreeBSD included (its sys.platform carries the
# major version, so it could not be a key here anyway).
_LIB_SUFFIXES = {"win32": (".dll",), "darwin": (".dylib", ".so")}
_lib_suffixes: Tuple[str, ...] = _LIB_SUFFIXES.get(sys.platform, (".so",))


def is_bundled_lib(name: str) -> bool:
    """Is ``name`` a shared library that travels with the executable?

    Matched on suffix, not an exact list, so a changed dependency needs no edit
    here; the ``.so.`` test catches the versioned ``libfoo.so.1.2`` spelling.
    """
    lower = name.lower()
    if lower.endswith(_lib_suffixes):
        return True
    if ".so" in _lib_suffixes and ".so." in lower:
        return True
    return False


def _symlink_or_copy(src: str, dst: str) -> None:
    """Create dst pointing at src; fall back to a copy where symlinks are
    unavailable (Windows without Developer Mode or admin)."""
    try:
        os.symlink(src, dst)
    except (OSError, NotImplementedError, AttributeError):
        shutil.copy2(src, dst)


def copy_bundled_libs(asy_under_test: str, dst_dir: str) -> None:
    """Symlink the shared libraries bundled beside ``asy_under_test`` into dst_dir.

    None of them is plain.asy, so staging them cannot change which candidate
    resolveSysdir() selects -- only whether the process gets far enough to
    report.  Symlinks keep the dynamic linker satisfied without consuming
    space on (possibly small) tmpfs mounts; a copy is the fallback for
    platforms without symlink permission.
    """
    os.makedirs(dst_dir, exist_ok=True)
    srcdir = os.path.dirname(asy_under_test)
    for name in os.listdir(srcdir):
        src = os.path.join(srcdir, name)
        if is_bundled_lib(name) and os.path.isfile(src):
            dst = os.path.join(dst_dir, name)
            if not os.path.exists(dst):
                _symlink_or_copy(src, dst)
    # A macOS bundle collects them into lib/ beside the binary instead, with the
    # references rewritten to @executable_path/lib/, so that directory travels
    # whole.  The guard keeps the destination fresh, so copytree needs no
    # dirs_exist_ok (3.8+).
    libdir = os.path.join(srcdir, "lib")
    staged_libdir = os.path.join(dst_dir, "lib")
    if os.path.isdir(libdir) and not os.path.exists(staged_libdir):
        copytree_writable(libdir, staged_libdir)


def stage_binary(dst_dir: str, asy_under_test: str) -> str:
    """Copy the asy binary, and its bundled libraries, into dst_dir; return the
    path to the copy."""
    os.makedirs(dst_dir, exist_ok=True)
    staged_asy = os.path.join(dst_dir, os.path.basename(asy_under_test))
    shutil.copy2(asy_under_test, staged_asy)
    copy_bundled_libs(asy_under_test, dst_dir)
    return staged_asy


def is_kpsewhich_build(
    asy_to_run: str, env: Optional[Mapping[str, str]] = None
) -> Optional[bool]:
    """Whether ``asy -version`` lists kpsewhich among its ENABLED OPTIONS, i.e.
    the binary was compiled with KPSEWHICH; None if -version could not be read.
    ``env`` is the child's environment; None means the inherited one.

    Asked of the binary itself so the build system need not relay how it was
    configured -- and so a stale binary cannot be mistaken for a fresh one.
    """
    try:
        run = subprocess.run(
            [asy_to_run, "-version"],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
    except OSError:
        return None
    # -version writes to stderr; ENABLED precedes DISABLED.
    _, sep, tail = run.stderr.partition("ENABLED OPTIONS:")
    if not sep:
        return None
    enabled = tail.split("DISABLED OPTIONS:")[0]
    return any(line.split()[:1] == ["kpsewhich"] for line in enabled.splitlines())
