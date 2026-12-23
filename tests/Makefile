.NOTPARALLEL:

# The top-level Makefile exports PYTHON, so an interpreter chosen there (or in
# the environment, e.g. on a system whose python3 is too old) runs these too.
PYTHON ?= python3

# Every subdirectory is a test suite, except the byte-cache Python leaves behind
# once any .py script here has been imported, and `idir/` which is a local
# scratch directory (gitignored) with no .asy files.
TESTDIRS = $(filter-out __pycache__/ idir/,$(wildcard */))

test: $(TESTDIRS) test_collections_errors test_surface_errors test_executable_path test_relocatable test_texlive_licenses test_render3d

$(TESTDIRS)::
	@echo
	../asy -dir ../base $@*.asy

test_collections_errors:
	@echo
	$(PYTHON) test_collections_errors.py

test_surface_errors:
	@echo
	$(PYTHON) test_surface_errors.py

# getExecutablePath(), through the sysdir candidate it feeds.  Listed before
# test_relocatable in `test:` above, and .NOTPARALLEL makes prerequisite order
# the run order, so a broken exedir is reported here rather than as a wrong
# sysdir in every row of the matrix.
test_executable_path:
	@echo
	$(PYTHON) test_executable_path.py --asy ../asy --asy-base-dir ../base

test_relocatable:
	@echo
	$(PYTHON) test_relocatable.py --asy ../asy --asy-base-dir ../base

# Skips (exit 77) unless ../asy is a TeX Live (--enable-texlive-build) binary.
# The top-level test: depends on copy-licenses, which stages ../doc/licenses.
test_texlive_licenses:
	@echo
	@$(PYTHON) test_texlive_licenses.py --asy ../asy --licenses ../doc/licenses || test $$? -eq 77

test_render3d:
	@echo
	@$(PYTHON) test_render3d.py || test $$? -eq 77

$(EXTRADIRS)::
	@echo
	../asy -dir ../base $@*.asy

clean:  FORCE
	rm -f *.eps

cleaner: FORCE clean

cleanest: FORCE cleaner

distclean: FORCE cleaner
maintainer-clean: FORCE cleanest

FORCE:
