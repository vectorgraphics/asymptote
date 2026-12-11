#!/usr/bin/env python3
"""asy --licenses=full in a TeX Live layout.

Stages <tmp>/tl/bin/x86_64-linux/asy, with the shared libraries bundled beside
it, and a fake kpsewhich that reports <tmp>/tl/texmf-dist as TEXMFMAIN; copies
the build's doc/licenses to <tmp>/tl/texmf-dist/doc/asymptote/licenses; and
checks that --licenses=full finds them three ways: with kpsewhich beside the
binary, through a symlinked bin directory as `tlmgr path add` creates, and with
kpsewhich found only on PATH.

Tests --asy-ctan if given, else --asy when it is itself a KPSEWHICH build
(--enable-texlive-build); otherwise skips (exit 77), as it does on Windows.

    python3 tests/test_texlive_licenses.py --asy ./asy --licenses doc/licenses
"""

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from typing import Mapping, Optional, Tuple

from asy_test_common import is_kpsewhich_build, stage_binary

# Annotations are written in the 3.7-compatible spelling (see py-version in
# .pylintrc): typing aliases rather than builtin generics (3.9) or PEP 604
# unions (3.10), so they stay valid at runtime on the oldest interpreter.

# The exit status of a skipped run, for ctest's SKIP_RETURN_CODE and the Makefile.
SKIP = 77

# Appended to the texmf copy of LICENSE.  Every directory resolveLicenseDir()
# might use holds a LICENSE, so only this line shows that the text came from
# the texmf copy, not from the compiled-in directory of an installed asy or
# from a real TeX Live tree that a kpsewhich on PATH reports.
MARK = "tl-lic: printed from the texmf copy"


def fake_kpsewhich(texmf: str) -> str:
    """A kpsewhich that knows only TEXMFMAIN, which it reports as ``texmf``."""
    return (
        "#!/bin/sh\n"
        'case "$1" in\n'
        f"  --var-value=TEXMFMAIN) echo {shlex.quote(texmf)};;\n"
        "  *) exit 1;;\n"
        "esac\n"
    )


def run(cmd: list, env: Optional[Mapping[str, str]] = None) -> Tuple[int, str]:
    """Run cmd; return its exit code and its stdout and stderr together.
    --licenses writes to stderr."""
    p = subprocess.run(
        cmd, capture_output=True, text=True, env=env, timeout=120, check=False
    )
    return p.returncode, p.stdout + p.stderr


def write_kpsewhich(dirpath: str, texmf: str) -> str:
    """Put a fake kpsewhich reporting ``texmf`` into dirpath; return its path."""
    path = os.path.join(dirpath, "kpsewhich")
    with open(path, "w", encoding="utf-8") as f:
        f.write(fake_kpsewhich(texmf))
    os.chmod(path, 0o755)
    return path


def select_binary(args: argparse.Namespace) -> Optional[str]:
    """The binary to test, or None after printing why there is none."""
    if os.name == "nt":
        print("SKIP: the fake kpsewhich is a shell script")
        return None
    # ctest runs without asy-check-test-deps having built asy-ctan, so a
    # missing asy-ctan is a skip; a missing --asy is a failure.
    candidate: str = args.asy_ctan or args.asy
    if not os.path.exists(candidate):
        if args.asy_ctan:
            print(f"SKIP: {candidate} not found")
            return None
        raise SystemExit(f"FAIL: {candidate} not found")
    kpse = is_kpsewhich_build(candidate)
    if kpse is None:
        raise SystemExit(f"FAIL: could not read {candidate} -version")
    if not kpse:
        if args.asy_ctan:
            raise SystemExit(
                f"FAIL: --asy-ctan {args.asy_ctan} does not list kpsewhich in -version"
            )
        print("SKIP: --asy is not a TeX Live (kpsewhich) build and no --asy-ctan given")
        return None
    return os.path.abspath(candidate)


class Checks:
    """Prints each check's outcome and counts passes, failures and skips."""

    def __init__(self) -> None:
        self.passed = 0
        self.failed = 0
        self.skipped = 0

    def check(self, cond: bool, desc: str, out: str = "") -> None:
        """Report one check; on failure, show the end of the output."""
        print(("ok   - " if cond else "FAIL - ") + desc)
        if cond:
            self.passed += 1
        else:
            self.failed += 1
            print("    " + out[-2000:].replace("\n", "\n    "))

    def skip(self, desc: str, why: str) -> None:
        """Report one check that could not run here."""
        print(f"SKIP - {desc}: {why}")
        self.skipped += 1

    def summary(self) -> int:
        """Print the totals; return the exit status.  Skips do not fail."""
        print(
            f"TeX Live license checks: {self.passed} passed, "
            f"{self.failed} failed, {self.skipped} skipped."
        )
        return 1 if self.failed else 0


def check_absent(checks: Checks, asy: str, licdir: str) -> None:
    """With the texmf copy gone, the error must name the texmf directory.

    The staged binary has no doc/licenses beside it, so the only directory left
    is the compiled-in one.  Unless that exists on this machine, the error must
    name the texmf directory, where a TeX Live user's files belong, not the
    compiled-in path on the build machine.  Where it does exist (an installed
    asy created it), using it is correct and the check is a skip.
    """
    shutil.rmtree(licdir)
    rc, out = run([asy, "--licenses=full"])
    missing = re.findall(r"license file not found: (.*)", out)
    reported = os.path.dirname(missing[0]) if missing else ""
    desc = "names the texmf directory when its copy is absent"
    if rc == 0 or (
        reported
        and reported != licdir
        and os.path.isfile(os.path.join(reported, "LICENSE"))
    ):
        checks.skip(desc, "the compiled-in license directory exists on this machine")
    else:
        checks.check(
            rc != 0
            and bool(missing)
            and all(os.path.dirname(p) == licdir for p in missing),
            desc,
            out,
        )


def check_symlinked(checks: Checks, asy: str, kpse: str, linkdir: str) -> None:
    """tlmgr path add: symlinks in another directory, so argv0 is the link."""
    os.makedirs(linkdir)
    link = os.path.join(linkdir, os.path.basename(asy))
    os.symlink(asy, link)
    os.symlink(kpse, os.path.join(linkdir, "kpsewhich"))
    rc, out = run([link, "--licenses=full"])
    checks.check(
        rc == 0 and MARK in out, "works through a symlinked bin directory", out
    )


def check_path(checks: Checks, asy_src: str, texmf: str, tmp: str) -> None:
    """No kpsewhich beside the binary: lookup() falls back to PATH.  The fake
    comes first on PATH, ahead of any real kpsewhich."""
    lone = stage_binary(os.path.join(tmp, "lone", "bin"), asy_src)
    fakedir = os.path.join(tmp, "fake-path")
    os.makedirs(fakedir)
    write_kpsewhich(fakedir, texmf)
    env = dict(os.environ, PATH=fakedir + os.pathsep + os.environ.get("PATH", ""))
    rc, out = run([lone, "--licenses=full"], env=env)
    checks.check(rc == 0 and MARK in out, "finds kpsewhich on PATH", out)


def run_checks(checks: Checks, asy_src: str, lic_src: str, tmp: str) -> None:
    """Build the miniature TeX Live tree in tmp and run every check."""
    texmf = os.path.join(tmp, "tl", "texmf-dist")
    licdir = os.path.join(texmf, "doc", "asymptote", "licenses")
    shutil.copytree(lic_src, licdir)
    with open(os.path.join(licdir, "LICENSE"), "a", encoding="utf-8") as f:
        f.write(f"\n{MARK}\n")

    # kpsewhich beside the binary, as in TeX Live's bin/<platform>/.
    bindir = os.path.join(tmp, "tl", "bin", "x86_64-linux")
    asy = stage_binary(bindir, asy_src)
    kpse = write_kpsewhich(bindir, texmf)
    rc, out = run([asy, "--licenses=full"])
    checks.check(rc == 0, "--licenses=full exits 0 in a texmf tree", out)
    checks.check(MARK in out, "prints LICENSE from the texmf tree", out)
    checks.check(not ("license file not found:" in out), "reports no missing file", out)

    check_symlinked(checks, asy, kpse, os.path.join(tmp, "usr-local-bin"))
    check_path(checks, asy_src, texmf, tmp)
    # Last: it deletes the texmf copy that the checks above read.
    check_absent(checks, asy, licdir)


def main() -> int:
    """Run the checks; return the exit status."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--asy", required=True)
    ap.add_argument("--asy-ctan", help="a TeX Live (KPSEWHICH) binary")
    ap.add_argument(
        "--licenses", required=True, help="the build's staged doc/licenses directory"
    )
    args = ap.parse_args()

    asy_src = select_binary(args)
    if asy_src is None:
        return SKIP
    lic_src = os.path.abspath(args.licenses)
    if not os.path.isfile(os.path.join(lic_src, "LICENSE")):
        print(f"FAIL: {args.licenses} is not a staged license directory")
        return 1

    checks = Checks()
    with tempfile.TemporaryDirectory(prefix="tl-lic.") as tmp:
        run_checks(checks, asy_src, lic_src, tmp)
    return checks.summary()


if __name__ == "__main__":
    sys.exit(main())
