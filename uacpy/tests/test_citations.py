"""Citations hold their evidence: a comment's line pin into uacpy's own
Python, a vendored-source address, an own-doc anchor and the diff blocks of
``third_party/MODIFICATIONS.md``, each checked against the file it names.

Read the repo, run nothing: DEV.md §10 (name the symbol, not the line) and
§9.1 (re-resolve every citation into a patched vendored file) are the rules.
"""
import re
from pathlib import Path

import pytest

from uacpy.tests._doc_gate import (
    package_python_files,
    _DOC_ANCHOR,
    _MIN_DOC_ANCHORS_RESOLVED,
    _MIN_QUOTED_DOC_ANCHORS,
    _NOT_DOCUMENTATION,
    _OWN_DOC_LINE_PIN,
    _REPO_ROOT,
    _line_pin_verdict,
    _repo_markdown,
    _resolve_markdown,
    _section_span,
)

#: Every test here pins a repo convention (sources, docs, packaging), not
#: runtime behaviour: ``-m "not convention"`` deselects the module.
pytestmark = pytest.mark.convention


# ── CI parity: the source conventions DEV.md states ─────────────────────────

_INTRA_PACKAGE_LINE_PIN = re.compile(r"\b([a-z_][a-z0-9_]*\.py):\d")


@pytest.mark.style
def test_no_comment_pins_a_line_number_in_another_python_file():
    """No comment or docstring cites ``some_module.py:NNN``.

    DEV.md §10: "Do not pin to current line numbers in nearby files; cite
    source-of-truth files (``AttenMod.f90:78``) instead." Vendored Fortran and
    C are the source of truth and change only on a re-vendor, so a line there
    is a stable address; uacpy's own files move every time anyone edits above
    the citation, so such a pin drifts onto unrelated code.

    Naming the symbol instead (``write_ssp_section``, ``Bellhop.run``) is
    both stable and easier to follow.

    ``tests/`` is covered on the same terms as the package: a test comment
    pinning a package line rots exactly as fast, and a reader who follows the
    address to unrelated code concludes the test's premise is false.
    """
    package = Path(_REPO_ROOT) / "uacpy"
    offenders = []
    for path in package_python_files(package):
        parts = set(path.parts)
        if "third_party" in parts:
            continue
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in _INTRA_PACKAGE_LINE_PIN.finditer(line):
                cited = match.group(1)
                if not list(package.rglob(cited)):
                    continue        # not one of ours — a third-party address
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: {match.group(0)}")

    assert not offenders, (
        "comment(s) pinning a line number inside the package (DEV.md §10 — "
        "cite the symbol instead):\n" + "\n".join(offenders)
    )


# The suffixes uacpy cites vendored source by. ``.py`` is deliberately absent:
# an intra-package address is the gate above's business, not this one's.
# ``md`` is here for the Markdown that ships *inside* ``third_party`` (the
# bellhopcuda docs). An address into uacpy's *own* Markdown matches this
# pattern too; it is handed to
# ``test_no_comment_pins_a_line_number_in_the_projects_own_docs`` below, which
# bans that form outright, rather than failed here as a vendored file the tree
# does not carry.
_VENDORED_SUFFIXES = ("f90", "f", "c", "h", "m", "tex", "md")

# The comma-separated list of single lines and ``NNN-NNN`` ranges an address
# may carry. Captured as one group, and split by the loop below, so that an
# address is either read in full or not matched at all: a pattern anchored on
# a lone ``\d+`` matches no part of ``RefCoef.f90:139-140,146-147`` and lets
# the whole thing through unread.
_ADDRESS = r"\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*"

# ``file.ext:ADDR``, optionally prefixed by the ``external:`` marker DEV.md
# §10 defines for source not vendored here.
_VENDORED_CITATION = re.compile(
    r"(?<![\w./-])(external:)?"
    r"([\w./-]+\.(?:" + "|".join(_VENDORED_SUFFIXES) + r")):"
    r"(" + _ADDRESS + r")(?![-\d])"
)

# A bare ``:NNN`` continuing the address beside it — ``oasvun31.f:421-448,
# :724`` names two places in one file, and neither the gate nor a reader
# should have to re-read the filename to know it.
#
# Only punctuation may stand between the two: a comma or slash, and the RST
# literal backticks a citation is usually wrapped in. A bare address that
# prose has separated from a filename stays unbound and is counted as skipped
# rather than bound by guess, because the nearest filename above it is often
# the wrong one — ``bellhop_writer.write_bellhop_env``'s record-order list
# names its file in prose ("``ReadEnvironmentBell.f90`` unless another file is
# named") and cites two other files along the way.
_BARE_CONTINUATION = re.compile(
    r"`{0,2}[ \t]*[,/][ \t]*`{0,2}:(" + _ADDRESS + r")(?![-\d])")

# The same separator left dangling at the end of a line, and the bare address
# that resumes on the next one — a continuation that wrapped, which in a
# comment block carries the next line's indent and ``#`` in front of it.
_CONTINUATION_OPENER = re.compile(r"`{0,2}[ \t]*[,/][ \t]*`{0,2}[ \t]*$")
_WRAPPED_CONTINUATION = re.compile(
    r"[ \t]*(?:#[ \t]*)?`{0,2}:(" + _ADDRESS + r")(?![-\d])")

# A bare address nothing bound. Counted, never failed. The lookbehind keeps
# Python slices (``data[:5]``) and format specs (``f"{x:9.5g}"``) out of the
# count, which would otherwise swamp it.
_BARE_ADDRESS = re.compile(r"(?<=[\s(`]):(" + _ADDRESS + r")(?![-\d])")

# A floor on coverage: below it the walk or the regex has stopped reaching the
# tree, and a green gate would mean nothing.
_MIN_CITATIONS_CHECKED = 900

# The same, for the bare continuations alone, so the binding above cannot
# lapse back to reading only the addresses that carry a filename of their own.
_MIN_BARE_CONTINUATIONS_BOUND = 90

# And for the Markdown side alone, so a walk that covers both file kinds
# cannot lapse back to Python-only and stay green on the Python count.
_MIN_MARKDOWN_CITATIONS_CHECKED = 40

# OASES is downloaded by ``./install.sh --oases yes`` into a gitignored tree,
# so a checkout without it cannot resolve a citation into it. With the tree
# absent, a citation naming one of these files is counted as skipped; with it
# present, every citation is resolved and
# ``test_the_oases_citation_list_is_the_set_the_tree_resolves`` holds this set
# to exactly the OASES files the package cites.
_OASES_TREE = _REPO_ROOT / "uacpy" / "third_party" / "oases"
_OASES_CITED_FILES = frozenset({
    "comdat.f", "comnrd.f", "compar.f", "comvol.f", "noiprm.f", "trford.f",
    "oasaun31.f", "oascun31.f", "oaseun31.f", "oasfun22.f", "oasgun21.f",
    "oashun21.f",
    "oasiun22.f", "oasiun23.f", "oasjun21.f", "oaskun21.f", "oasmun21_bin.f",
    "oasnun22.f", "oassun26.f", "oasvun31.f", "recarr.f",
    "unoasn22.f", "unoasp22.f", "unoasr21.f", "unoass21.f", "unoassp30.f",
    "unoast31.f",
    "oases.tex", "oases_gen.tex", "oases_graph.tex", "oases_install.tex",
    "oases_intro.tex", "oasn.tex", "oasp.tex", "oasr.tex", "oass.tex", "oassp.tex", "oast.tex",
})


def _cites_the_absent_oases_tree(cited_path):
    """Whether ``cited_path`` names an OASES file on a checkout without the
    OASES tree, where it cannot be resolved."""
    return (not _OASES_TREE.is_dir()
            and Path(cited_path).name in _OASES_CITED_FILES)


def _citing_sources():
    """Every file of uacpy's own that may carry a vendored address.

    The package's Python, plus uacpy's own Markdown: ``DOCUMENTATION.md``, the
    ``README.md`` beside it, the guide / model / dev pages under ``docs/``, and
    the ``MODIFICATIONS.md`` that records the local patches to the vendored
    tree. Prose cites ``ram.f90:169`` exactly the way a docstring does, and the
    address resolves — or fails to — by the same rule, so reading only the
    Python left those addresses unchecked.

    ``docs/superpowers`` is *included*, unlike in ``test_documentation.py``'s
    API scan: a page of working notes may use an API that has since moved, but
    a line number into frozen vendored source is either right or wrong whenever
    it was written. Vendored Markdown is excluded on the same ground as
    vendored Python — it is not uacpy's citation.
    """
    package = Path(_REPO_ROOT) / "uacpy"
    paths = [path for path in package_python_files(package)
             if "third_party" not in path.parts]
    markdown = [Path(_REPO_ROOT) / "DOCUMENTATION.md",
                Path(_REPO_ROOT) / "README.md",
                package / "third_party" / "MODIFICATIONS.md"]
    markdown += sorted((Path(_REPO_ROOT) / "docs").rglob("*.md"))
    paths += [path for path in markdown
              if path.is_file() and not set(path.parts) & _NOT_DOCUMENTATION]
    return paths


def test_vendored_citations_resolve_and_single_line_targets_carry_code():
    """Every element of an ``AttenMod.f90:78``-style address is read.

    A single-line target that is blank is the cheap end of citation drift: the
    address still resolves, so nothing complains, but the evidence it was
    written for has moved a line or two away. A range is exempt from that
    check — a range spanning a blank line is ordinary — but it is still
    resolved, so its ``external:`` marking is checked and its end is required
    to fall inside the file.

    Each element of a comma-continued address (``RefCoef.f90:139-140,146-147``
    cites two ``IF`` arms) is checked on its own terms; a range in the list
    does not exempt the single lines beside it.

    A bare ``:NNN`` that continues the address beside it (``oasvun31.f:421-448,
    :724``) is read against that same file, on the same line or wrapped onto
    the next line of the same comment. Binding reaches no further than the
    punctuation between the two, so a bare address that prose has separated
    from a filename is counted as skipped instead — see ``_BARE_CONTINUATION``.

    The walk covers uacpy's Markdown as well as its Python — see
    :func:`_citing_sources`. Prose cites the Fortran the way a docstring does,
    and 76 of the single-line targets read here live in ``DOCUMENTATION.md``,
    the pages under ``docs/`` and ``third_party/MODIFICATIONS.md``.

    Five groups are skipped rather than guessed at, and the counts ride along
    in every failure message so the coverage stays visible:

    * ``external:``-marked addresses — the CMRE janus-c reference the JANUS
      receiver is transcribed from is not vendored, so nothing here can read
      them. Fifteen at the time of writing, in ``comms/janus.py``,
      ``tests/test_comms.py`` and ``docs/DEV.md``.
    * basenames that resolve to more than one vendored file — ``sspMod.f90``
      (Bellhop's and misc's), ``compar.f`` (``src`` and ``pulsplot``) and
      ``ram1.5.f`` ship more than once each, so a bare basename does not say
      which. Seven at the time of writing; qualify the citation with a
      directory to have them checked.
    * bare ``:NNN`` addresses no citation beside them could bind, and those
      continuing a citation that was itself skipped. Around 550 at the time of
      writing, most of them prose (``:113 scales by c²/ω``); name the file to
      have one checked.
    * addresses into uacpy's own Markdown, which are banned rather than
      resolved — ``test_no_comment_pins_a_line_number_in_the_projects_own_docs``
      owns that population.
    * on a checkout without the OASES tree (``./install.sh --oases yes`` puts
      it in place), addresses into a file of ``_OASES_CITED_FILES``. Every
      other citation is still resolved there, and with the tree present these
      are resolved too.

    An address that resolves to nothing *without* the marker fails, because it
    is indistinguishable from a typo. One that carries the marker but *does*
    resolve fails too: the marker asserts unverifiability, and the tree can
    verify it.
    """
    package = Path(_REPO_ROOT) / "uacpy"
    by_name: dict = {}
    for path in (package / "third_party").rglob("*"):
        if path.is_file():
            by_name.setdefault(path.name, []).append(path)

    body_cache: dict = {}
    counts = {'checked': 0, 'spanned': 0, 'bound_bare': 0,
              'skipped_bare': 0, 'markdown': 0, 'oases_unread': 0}
    external, ambiguous, unmarked, offenders = [], [], [], []
    own_doc, oases_absent = [], []
    # Stands in for the file a citation into the absent OASES tree names, so
    # the bare continuations after it still bind to it; ``read`` counts their
    # elements as unread instead of resolving them.
    absent_oases_file = object()

    def read(address, vendored, where):
        """Read every element of ``address`` against ``vendored``'s body."""
        if vendored is absent_oases_file:
            counts['oases_unread'] += len(address.split(","))
            return
        if vendored not in body_cache:
            body_cache[vendored] = vendored.read_text(
                encoding="utf-8", errors="replace").splitlines()
        body = body_cache[vendored]
        for element in address.split(","):
            if "-" in element:
                counts['spanned'] += 1
                end = int(element.split("-")[1])
                if end > len(body):
                    offenders.append(
                        f"{where} — the range {element} ends past the "
                        f"file's last line {len(body)}")
                continue
            counts['checked'] += 1
            target = int(element)
            if target > len(body):
                offenders.append(
                    f"{where} — line {target} is past the file's last "
                    f"line {len(body)}")
            elif not body[target - 1].strip():
                offenders.append(f"{where} — line {target} is blank")

    def read_continuations(line, at, vendored, name, prefix, bound):
        """Read the bare addresses continuing the one that ended at ``at``.

        ``vendored`` is ``None`` when the citation they continue was itself
        skipped, and they are then counted as skipped too. Returns the
        position past the last one, so the caller can see whether the line
        ends mid-address.
        """
        while True:
            more = _BARE_CONTINUATION.match(line, at)
            if more is None:
                return at
            bound.append(more.span())
            if vendored is None:
                counts['skipped_bare'] += 1
            else:
                counts['bound_bare'] += 1
                read(more.group(1), vendored,
                     f"{prefix} :{more.group(1)} (continuing {name})")
            at = more.end()

    for path in _citing_sources():
        markdown_at = counts['checked'] if path.suffix == ".md" else None
        # The citation a bare address at the start of the next line continues,
        # or ``None`` when the line before it ended no address mid-list.
        wrapping = None
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            prefix = f"{path.relative_to(_REPO_ROOT)}:{lineno}:"
            bound = [m.span() for m in _VENDORED_CITATION.finditer(line)]
            carry = None

            resumed = wrapping and _WRAPPED_CONTINUATION.match(line)
            if resumed:
                vendored, name = wrapping
                bound.append(resumed.span())
                counts['bound_bare'] += 1
                read(resumed.group(1), vendored,
                     f"{prefix} :{resumed.group(1)} (continuing {name})")
                at = read_continuations(line, resumed.end(), vendored, name,
                                        prefix, bound)
                if _CONTINUATION_OPENER.search(line[at:]):
                    carry = wrapping
            wrapping = None

            for match in _VENDORED_CITATION.finditer(line):
                where = f"{prefix} {match.group(0)}"
                wanted = Path(match.group(2)).parts
                hits = [p for p in by_name.get(wanted[-1], ())
                        if p.parts[-len(wanted):] == wanted]
                vendored = None
                if match.group(1):
                    external.append(where)
                    if hits:
                        offenders.append(
                            f"{where} — marked external, but "
                            f"{hits[0].relative_to(_REPO_ROOT)} is vendored")
                elif not hits and match.group(2).endswith(".md"):
                    # An address into uacpy's own Markdown, which is banned
                    # outright rather than resolved — see
                    # ``test_no_comment_pins_a_line_number_in_the_projects_own_docs``,
                    # which owns that population. Handing it there keeps one
                    # gate per rule: this one reads addresses into frozen
                    # vendored source, and own Markdown is not frozen.
                    own_doc.append(where)
                elif not hits and _cites_the_absent_oases_tree(
                        match.group(2)):
                    oases_absent.append(where)
                    vendored = absent_oases_file
                elif not hits:
                    unmarked.append(where)
                elif len(hits) > 1:
                    ambiguous.append(where)
                else:
                    vendored = hits[0]
                    read(match.group(3), vendored, where)
                at = read_continuations(line, match.end(), vendored,
                                        match.group(2), prefix, bound)
                if vendored is not None and _CONTINUATION_OPENER.search(
                        line[at:]):
                    carry = (vendored, match.group(2))
            wrapping = carry

            for stray in _BARE_ADDRESS.finditer(line):
                if not any(a <= stray.start() < b for a, b in bound):
                    counts['skipped_bare'] += 1

        if markdown_at is not None:
            counts['markdown'] += counts['checked'] - markdown_at

    checked = counts['checked']
    coverage = (f"{checked} single lines checked ({counts['markdown']} of "
                f"them in Markdown), {counts['spanned']} ranges "
                f"resolved, {counts['bound_bare']} bare continuations bound, "
                f"{counts['skipped_bare']} bare addresses skipped as unbound, "
                f"{len(ambiguous)} skipped as ambiguous, {len(external)} "
                f"skipped as external, {len(own_doc)} handed to the own-doc "
                f"line-pin gate, {len(oases_absent)} citations and "
                f"{counts['oases_unread']} bare continuations of them skipped "
                f"because the OASES tree is not installed")
    assert not offenders, (
        "citation(s) into the vendored tree whose target carries no code — "
        f"the evidence has drifted ({coverage}):\n" + "\n".join(offenders)
    )
    assert not unmarked, (
        "citation(s) naming a file that is not under uacpy/third_party. Give "
        "an address into un-vendored source the ``external:`` prefix (DEV.md "
        f"§10) so its unverifiability is visible ({coverage}):\n"
        + "\n".join(unmarked)
    )
    assert checked >= _MIN_CITATIONS_CHECKED, (
        f"the citation gate reached only {checked} citations, under the "
        f"{_MIN_CITATIONS_CHECKED} floor — it has stopped covering the tree "
        f"({coverage})"
    )
    assert counts['bound_bare'] >= _MIN_BARE_CONTINUATIONS_BOUND, (
        f"the gate bound only {counts['bound_bare']} bare continuations, "
        f"under the {_MIN_BARE_CONTINUATIONS_BOUND} floor — it has stopped "
        f"reading the addresses that carry no filename of their own "
        f"({coverage})"
    )
    assert counts['markdown'] >= _MIN_MARKDOWN_CITATIONS_CHECKED, (
        f"the gate read only {counts['markdown']} citations in Markdown, "
        f"under the {_MIN_MARKDOWN_CITATIONS_CHECKED} floor — it has stopped "
        f"covering uacpy's own prose and is checking the Python alone "
        f"({coverage})"
    )


def test_the_citation_walk_reads_the_projects_own_markdown():
    """The gates above read uacpy's prose as well as its Python.

    Every file kind that carries a vendored address has to be in the walk, and
    each of the four Markdown homes is here for its own reason:
    ``DOCUMENTATION.md`` is the parameter reference, the pages under ``docs/``
    are the guide and the per-model notes, ``MODIFICATIONS.md`` records the
    local patches address by address, and the working notes under
    ``docs/superpowers`` argue from the Fortran the same way — that tree is
    an untracked dev-checkout companion, so its participation is asserted
    only where it exists. Vendored Markdown is excluded — it is not uacpy's
    citation.
    """
    sources = _citing_sources()
    relative = {str(path.relative_to(_REPO_ROOT)) for path in sources}

    assert "DOCUMENTATION.md" in relative
    assert "uacpy/third_party/MODIFICATIONS.md" in relative
    assert "docs/models/kraken.md" in relative
    if (_REPO_ROOT / "docs" / "superpowers").is_dir():
        assert any(name.startswith("docs/superpowers/")
                   for name in relative)
    assert "uacpy/models/ram/_collins.py" in relative

    vendored = [path for path in sources
                if path.suffix == ".md" and "third_party" in path.parts
                and path.name != "MODIFICATIONS.md"]
    assert not vendored, f"vendored Markdown in the walk: {vendored}"


# ── the third drift signature: a target that only closes a block ───────────
#
# The gate above sees two of them — a blank target and one past the file's
# last line. A third is legible without reading the claim: a line that carries
# no expression at all. ``end if``, ``continue``, a bare ``end`` assert
# nothing, so nothing a citing comment says can be evidenced there, and the
# statement the claim names is a line or two away. That is precisely what an
# insertion above the citation leaves behind.
#
# The BROAD form of the rule — reject every target carrying no executable
# statement, comments included — was measured over the single-line citations
# that resolve into the vendored tree and rejected: 56 flags, around 50 of
# them legitimate. Citing a comment is often the *most* authoritative thing to
# do (``kraken.f90:212`` cites a commented-out line, which IS the evidence;
# ``bellhop.f90:50`` cites ``! NPts, Sigma not used by BELLHOP``), and 22 more
# were ``ELSE IF (OPT(I).EQ.'G')`` option-parsing arms, where the cited
# statement is itself the claim. A ~50-entry whitelist bought a handful of
# catches, which is the maintenance tax this suite's precedent refuses.
#
# The NARROW form below, measured on the same citations, flags 6: four
# drifts and the two exempted addresses. A drift of this kind cites an ``end
# if`` a line or two above the statement it claims (``clen(m)=0e0`` in
# ``oaseun31.f``, ``NX=MIN0(NX,2*NP)`` in ``unoasp22.f``); they are written
# out here rather than in address form, since a gate that read them as live
# citations would flag its own commentary.

# A line that is nothing but the end of a block, with the F77 statement label
# and the trailing inline comment a real one may carry. ``ELSE`` and ``GO TO
# n`` are deliberately absent: they say which arm and where control goes, so
# they can be the evidence, and ``oaseun31.f:2310`` is cited for exactly that.
_BARE_BLOCK_ENDER = re.compile(
    r"[ \t]*(?:\d+[ \t]+)?"
    r"(?:end(?:[ \t]*(?:if|do|while|select|subroutine|function|program"
    r"|module|type|block|interface)(?:[ \t]+\w+)?)?"
    r"|contains|return|continue)"
    r"[ \t]*(?:!.*)?",
    re.IGNORECASE)

# The addresses where the block-ender IS the evidence, keyed by the vendored
# address rather than by the citing site: the Python moves every time anyone
# edits above the comment, while the vendored line moves only on a re-vendor,
# which invalidates every citation into that file anyway. The one entry below
# licenses the two sites that make the same claim — the writer's option-letter
# table and the test that pins it.
_STRUCTURAL_TARGET_IS_THE_EVIDENCE = {
    'unoasn22.f:727': "the claim is that OASN's GETOPT ladder ends with a "
                      "bare END IF, dropping an unknown option letter in "
                      "silence — the empty block-ender is what a reader has "
                      "to see",
}


def _single_line_vendored_targets():
    """Yield ``(where, vendored, lineno, text)`` per single-line target.

    The traversal is the resolve gate's, over the same module-level patterns,
    reduced to what a content check needs: the addresses that name one line of
    one unambiguously resolved vendored file. What that gate counts and
    reports on — ``external:`` markings, ambiguous basenames, ranges, the bare
    addresses nothing binds — is dropped here rather than re-classified, so
    the two are not two accounts of one census that could disagree about it.
    """
    package = Path(_REPO_ROOT) / "uacpy"
    by_name: dict = {}
    for path in (package / "third_party").rglob("*"):
        if path.is_file():
            by_name.setdefault(path.name, []).append(path)

    body_cache: dict = {}

    def elements(address, vendored, where):
        if vendored not in body_cache:
            body_cache[vendored] = vendored.read_text(
                encoding="utf-8", errors="replace").splitlines()
        body = body_cache[vendored]
        for element in address.split(","):
            if "-" in element:
                continue            # a range spans structure legitimately
            target = int(element)
            if target <= len(body):
                yield where, vendored, target, body[target - 1]

    def continuations(line, at, vendored, name, prefix):
        """The bare ``:NNN`` addresses continuing the one that ended at ``at``.

        Returns the position past the last of them, so the caller can see
        whether the line ends mid-address, and the targets they name — none
        when the citation they continue was itself skipped.
        """
        found = []
        while True:
            more = _BARE_CONTINUATION.match(line, at)
            if more is None:
                return at, found
            if vendored is not None:
                found.extend(elements(
                    more.group(1), vendored,
                    f"{prefix} :{more.group(1)} (continuing {name})"))
            at = more.end()

    for path in _citing_sources():
        wrapping = None
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            prefix = f"{path.relative_to(_REPO_ROOT)}:{lineno}:"
            carry = None

            resumed = wrapping and _WRAPPED_CONTINUATION.match(line)
            if resumed:
                vendored, name = wrapping
                yield from elements(
                    resumed.group(1), vendored,
                    f"{prefix} :{resumed.group(1)} (continuing {name})")
                at, found = continuations(line, resumed.end(), vendored,
                                          name, prefix)
                yield from found
                if _CONTINUATION_OPENER.search(line[at:]):
                    carry = wrapping
            wrapping = None

            for match in _VENDORED_CITATION.finditer(line):
                where = f"{prefix} {match.group(0)}"
                wanted = Path(match.group(2)).parts
                hits = [p for p in by_name.get(wanted[-1], ())
                        if p.parts[-len(wanted):] == wanted]
                vendored = None
                if not match.group(1) and len(hits) == 1:
                    vendored = hits[0]
                    yield from elements(match.group(3), vendored, where)
                at, found = continuations(line, match.end(), vendored,
                                          match.group(2), prefix)
                yield from found
                if vendored is not None and _CONTINUATION_OPENER.search(
                        line[at:]):
                    carry = (vendored, match.group(2))
            wrapping = carry


def test_no_citation_resolves_to_a_bare_block_ender():
    """A single-line target must carry an expression, not just close a block.

    ``end if``, ``end do``, ``continue``, ``return``, ``CONTAINS``, a bare
    ``end``: a line that states nothing cannot be what a comment's claim rests
    on, so an address that lands on one has drifted off the statement it was
    written for. Ranges are exempt — a range spanning a block-ender is
    ordinary — and so are the addresses in
    ``_STRUCTURAL_TARGET_IS_THE_EVIDENCE``, where the empty block IS the
    claim.

    **What this cannot see, which is the point.** No address check can tell
    that a citation resolves to the wrong *statement*. A blank target, a
    target past the file's end and a bare block-ender are the entire set of
    drift signatures a machine can read without understanding the claim;
    everything else lands on ordinary code and passes. Measured on 26
    addresses shifted by one patch to a vendored file: the resolve gate above
    catches 1 (the one landing on a blank line) and this rule 1 more; the
    other 24 point at real code unrelated to their claims, and nothing here
    can find them. That is why ``docs/DEV.md`` §9.1 requires a patch to a vendored
    file to be followed by re-resolving every citation into it *from the
    claim*, and why these gates are a floor rather than the check.
    """
    examined, flagged, exempt_seen = 0, [], set()
    for where, vendored, lineno, text in _single_line_vendored_targets():
        examined += 1
        if not _BARE_BLOCK_ENDER.fullmatch(text):
            continue
        address = f"{vendored.name}:{lineno}"
        if address in _STRUCTURAL_TARGET_IS_THE_EVIDENCE:
            exempt_seen.add(address)
            continue
        flagged.append(f"{where} — line {lineno} is {text.strip()!r}, which "
                       f"closes a block and states nothing")

    assert not flagged, (
        "citation(s) whose target only closes a block — the statement the "
        "claim names is a line or two away, which is what an insertion above "
        "the citation does to an address. Re-resolve from what the comment "
        "claims (DEV.md §9.1), not by adding the offset "
        f"({examined} single-line targets examined):\n" + "\n".join(flagged)
    )
    assert examined >= _MIN_CITATIONS_CHECKED, (
        f"the rule reached only {examined} single-line targets, under the "
        f"{_MIN_CITATIONS_CHECKED} floor the resolve gate uses over the same "
        f"population — the walk or the patterns have stopped covering the tree"
    )
    # An exemption into OASES cannot be seen without the OASES tree.
    stale = {address for address in
             set(_STRUCTURAL_TARGET_IS_THE_EVIDENCE) - exempt_seen
             if not _cites_the_absent_oases_tree(address.split(":")[0])}
    assert not stale, (
        "exemption(s) nothing cites any more, or that no longer resolve to a "
        "block-ender — drop them rather than leaving a licence standing over "
        f"an address: {sorted(stale)}"
    )


@pytest.mark.requires_oases
def test_the_oases_citation_list_is_the_set_the_tree_resolves():
    """``_OASES_CITED_FILES`` names the files the citation gates skip when the
    OASES tree is absent, so with the tree present it must be exactly the
    basenames of the files under ``uacpy/third_party/oases`` that the package
    cites: a missing name fails a checkout without OASES, and a name no longer
    cited would skip nothing."""
    oases = _OASES_TREE.resolve()
    by_name: dict = {}
    for path in (_REPO_ROOT / "uacpy" / "third_party").rglob("*"):
        if path.is_file():
            by_name.setdefault(path.name, []).append(path)
    cited = set()
    for source in _citing_sources():
        for match in _VENDORED_CITATION.finditer(
                source.read_text(encoding="utf-8")):
            wanted = Path(match.group(2)).parts
            for hit in by_name.get(wanted[-1], ()):
                if (hit.parts[-len(wanted):] == wanted
                        and oases in hit.resolve().parents):
                    cited.add(hit.name)
    assert cited == set(_OASES_CITED_FILES), (
        f"cited but not listed: {sorted(cited - _OASES_CITED_FILES)}; "
        f"listed but not cited: {sorted(_OASES_CITED_FILES - cited)}")


# ── Markdown citations ─────────────────────────────────────────────────────
#
# Vendored Fortran is frozen between re-vendors, so a line number into it is a
# stable address. uacpy's own Markdown is not: it is edited whenever anything
# it describes changes, and every insertion above a citation moves it
# (measured over the package's ``*.md:NNN`` citations: 16 of 35 pointed
# somewhere other than their evidence, two onto blank lines).
#
# So an own-doc citation names a numbered section and quotes the sentence it
# leans on: ``docs/models/kraken.md §6.5 "asking for leaky ones finds 27"``.
# The quote is the address — it moves with the text instead of away from it —
# and the section is how a reader gets there. This is the Markdown form of the
# rule ``test_no_comment_pins_a_line_number_in_another_python_file`` applies to
# Python (DEV.md §10: name the symbol, not the line).


@pytest.mark.style
def test_no_comment_pins_a_line_number_in_the_projects_own_docs():
    """No comment or docstring addresses ``docs/models/kraken.md`` by line.

    uacpy's own Markdown moves under its citations the same way its Python
    does, and faster: measured over such pins, 16 of 35 pointed at text that
    did not support the citing comment (18 of 30 re-derived against git
    history), against 4 of 7 for Python's. Cite ``file.md §N "a phrase from
    it"`` instead — checked by
    :func:`test_every_doc_section_anchor_resolves_and_carries_its_quote`.

    Exactly two addresses are let through, and neither is let through for
    being unreadable. Markdown under ``uacpy/third_party`` keeps its line
    numbers — it is vendored, frozen between re-vendors, and read by
    :func:`test_vendored_citations_resolve_and_single_line_targets_carry_code`
    like the Fortran beside it. And an ``external:``-marked address is the
    DEV.md §10 escape hatch for Markdown that lives outside this repo, where
    nothing here could check a section either.

    Everything else is an offence **whether or not the path resolves**. For
    Python an unresolvable name means "not ours"; for Markdown it means the
    opposite: ``README.md`` names four files in this repo, so a rule that
    skipped what it cannot resolve would wave its line pins through.
    Resolution is what it takes to *check* an address, never what it takes to
    *forbid* one.

    Does NOT catch: an own-doc line pin written *inside* a Markdown page,
    since only ``.py`` is walked here. The vendored-citation gate above hands
    such an address to this rule rather than failing on it, so what the pair
    leaves unchecked is exactly that case (e.g. a "Files: Modify" edit list
    in a plan under ``docs/superpowers``, where a line number is a target
    rather than a claim).
    """
    package = Path(_REPO_ROOT) / "uacpy"
    by_name = _repo_markdown()
    assert by_name, "no Markdown found in the repo — the walk is broken"

    offenders = []
    for path in package_python_files(package):
        if "third_party" in path.parts:
            continue
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in _OWN_DOC_LINE_PIN.finditer(line):
                verdict = _line_pin_verdict(
                    by_name, bool(match.group(1)), match.group(2))
                if verdict is None:
                    continue
                offenders.append(
                    f"{path.relative_to(_REPO_ROOT)}:{lineno}: "
                    f"{match.group(0)}… → {verdict}")

    assert not offenders, (
        "citation(s) pinning a line number in Markdown. Those lines move on "
        "every edit above them; name the section and quote the sentence "
        "instead — ``kraken.md §6.5 \"asking for leaky ones finds 27\"``. An "
        "address into Markdown outside this repo takes the ``external:`` "
        "prefix (DEV.md §10) so its unverifiability is visible:\n"
        + "\n".join(offenders)
    )


def test_every_doc_section_anchor_resolves_and_carries_its_quote():
    """Every ``file.md §N "phrase"`` address points at that phrase.

    Three things are read: the file resolves inside the repo, a heading
    numbered ``N`` exists in it, and the quoted phrase appears on a line
    *inside that section*. The third is the one that makes the address an
    address — when a doc is rewritten, the phrase stops matching and the gate
    names the citing comment whose premise just changed. An insertion
    somewhere above, which is what broke the line pins this replaced, moves
    nothing.

    The quote is optional — a bare ``ram.md §5`` gets the first two checks
    only — but ``_MIN_QUOTED_DOC_ANCHORS`` keeps the third from quietly
    emptying out. It has to sit on one source line here *and* match within one
    line of the document, so keep the phrase short and expect an inline
    ``**bold**`` or ``` `code` ``` marker to sit between two words that read
    as adjacent.

    Does NOT catch, in rough order of how likely each is to bite:

    * **A quote taken from the wrong place in the right section.** The sharpest
      hole, and the one that produced a real defect here: converting a *stale*
      line pin by quoting whatever now sits at that line number launders the
      drift into a form the gate cannot see, because the quote really is in
      §N. ``test_kraken.py``'s range-dependent-BROADBAND test was converted
      that way and ended up citing a sentence about sub-cutoff bins. Convert
      from the **claim**, never from the address.
    * **Coarse sections.** ``DOCUMENTATION.md §7`` is 373 lines and ``§18`` is
      322, so "the phrase is somewhere in §N" is a weak constraint there. It
      is the quote, not the section, doing the work in those files.
    * **A quote that wrapped** onto the next source line: it degrades to a
      bare section reference, silently. That is what ``_MIN_QUOTED_DOC_ANCHORS``
      watches for in aggregate — it cannot name the one that slipped.
    * **A quote matched inside a fenced code block.** The section span is not
      filtered, so an example line can stand in as evidence for prose.
    * A phrase that survives verbatim while the argument around it is
      rewritten; a claim that was never true; a section renumbered so ``§N``
      still exists but now covers something else *and* still contains the
      phrase; a document with an unbalanced fence (see :func:`_headings`).
    * Citations inside ``.md`` files, since only ``.py`` is walked; and a
      phrase against Markdown outside this repo, or one whose basename is
      ambiguous — both are skipped here, though a *line pin* to either is
      still banned by the gate above.
    """
    package = Path(_REPO_ROOT) / "uacpy"
    by_name = _repo_markdown()
    assert by_name, "no Markdown found in the repo — the walk is broken"

    body_cache: dict = {}
    resolved = quoted = 0
    unresolved, offenders = [], []

    for path in package_python_files(package):
        if "third_party" in path.parts:
            continue
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1):
            for match in _DOC_ANCHOR.finditer(line):
                cited, section, quote = match.groups()
                where = (f"{path.relative_to(_REPO_ROOT)}:{lineno}: "
                         f"{cited} §{section}"
                         + (f" \"{quote}\"" if quote else ""))
                target = _resolve_markdown(by_name, cited)
                if target is None:
                    unresolved.append(where)
                    continue
                if target not in body_cache:
                    body_cache[target] = target.read_text(
                        encoding="utf-8").splitlines()
                body = body_cache[target]
                span = _section_span(body, section)
                if span is None:
                    offenders.append(
                        f"{where} — no heading numbered §{section} in "
                        f"{target.relative_to(_REPO_ROOT)}")
                    continue
                first, last = span
                resolved += 1
                if quote is None:
                    continue
                quoted += 1
                if not any(quote in row for row in body[first:last + 1]):
                    hit = next((i + 1 for i, row in enumerate(body)
                                if quote in row), None)
                    moved = (f"; it is on line {hit}, outside §{section} "
                             f"(lines {first + 1}-{last + 1})" if hit else
                             "; it is nowhere in the file")
                    offenders.append(
                        f"{where} — the quoted phrase is not in "
                        f"§{section} of "
                        f"{target.relative_to(_REPO_ROOT)}{moved}")

    coverage = (f"{resolved} anchors resolved, {quoted} of them quoted")
    assert not offenders, (
        "doc citation(s) whose evidence has moved or been rewritten — reread "
        "the section and requote it, or move the citation to the section that "
        f"now carries the claim ({coverage}):\n" + "\n".join(offenders)
    )
    assert not unresolved, (
        "doc citation(s) naming a Markdown file this repo does not contain "
        f"({coverage}):\n" + "\n".join(unresolved)
    )
    assert resolved >= _MIN_DOC_ANCHORS_RESOLVED, (
        f"the doc-anchor gate resolved only {resolved} citations, under the "
        f"{_MIN_DOC_ANCHORS_RESOLVED} floor — the citation form or the walk "
        f"has drifted and the gate is checking almost nothing ({coverage})"
    )
    assert quoted >= _MIN_QUOTED_DOC_ANCHORS, (
        f"only {quoted} doc anchors carried a checkable quote, under the "
        f"{_MIN_QUOTED_DOC_ANCHORS} floor — the strong half of this gate has "
        f"lapsed into checking that section numbers exist ({coverage})"
    )


# ── MODIFICATIONS.md diff blocks vs the vendored source they describe ──────

#: ``## <heading>`` in ``MODIFICATIONS.md`` -> the ``third_party/`` directory
#: it documents. A heading not listed here has no vendored tree to check its
#: blocks against, and its diff blocks are counted as skipped rather than
#: guessed at.
_MODIFICATION_ROOTS = {
    'Acoustics Toolbox': 'Acoustics-Toolbox',
    'ramsurf': 'ramsurf',
    'ramgeo': 'ramgeo',
    'mpiramS': 'mpiramS',
}


def _modification_diff_blocks():
    """``(target_path, block_start_line, added_lines, removed_lines)`` for each
    ```diff`` block whose section names a vendored file that exists.

    A ``###`` heading carries the path in backticks, relative to the tree its
    ``##`` heading names. Blocks under a heading with no such path — the
    'Build system' / 'Dispatcher' / 'Enlarged array dimensions' sections —
    resolve to nothing and are returned as skips.
    """
    import re

    third_party = _REPO_ROOT / "uacpy" / "third_party"
    text = (third_party / "MODIFICATIONS.md").read_text(encoding="utf-8")
    blocks, skipped = [], 0
    root = target = None
    in_diff = False
    block, start = [], 0
    for lineno, line in enumerate(text.splitlines(), 1):
        if line.startswith('## '):
            head = line[3:].split('(')[0].split('—')[0].split('--')[0].strip()
            root, target = _MODIFICATION_ROOTS.get(head), None
        elif line.startswith('### '):
            match = re.search(r'`([^`]+)`', line[4:])
            target = None
            if match and root:
                candidate = third_party / root / match.group(1)
                target = candidate if candidate.is_file() else None
        elif line.startswith('```diff'):
            in_diff, block, start = True, [], lineno
        elif in_diff and line.startswith('```'):
            in_diff = False
            if target is None:
                skipped += 1
            else:
                added = [ln[1:].strip() for ln in block if ln.startswith('+')]
                removed = {ln[1:].strip() for ln in block
                           if ln.startswith('-')}
                blocks.append((target, start, added, removed))
        elif in_diff:
            block.append(line)
    return blocks, skipped


def test_every_added_line_in_modifications_md_is_in_the_vendored_source():
    """The ``+`` side of each diff block is the patched source, so every one
    of those lines has to be findable in the file the block names.

    Lines that are also on the ``-`` side are skipped: a block that shows a
    line moving, or a context line the diff quotes both ways, is not a claim
    about the final state. Nothing else re-checks these blocks — the
    citation-drift gate reads ``MODIFICATIONS.md`` as a *citing source*
    (do its ``file:line`` addresses resolve), never as a diff to re-apply, so
    a ``+`` line that drifted from the code it claims to show is invisible.
    """
    blocks, _ = _modification_diff_blocks()
    stale = []
    for target, start, added, removed in blocks:
        source = {ln.strip() for ln
                  in target.read_text(encoding='utf-8',
                                      errors='replace').splitlines()}
        for line in added:
            if line and line not in removed and line not in source:
                stale.append(f"{target.name} (block at "
                             f"MODIFICATIONS.md line {start}): {line!r}")
    assert not stale, (
        "diff block(s) in MODIFICATIONS.md show a patched line that is not in "
        "the vendored source:\n  " + "\n  ".join(stale))


def test_the_modifications_diff_sweep_reads_real_blocks():
    """A resolver that matched nothing would pass the gate above silently."""
    blocks, skipped = _modification_diff_blocks()
    assert len(blocks) >= 20, f"only {len(blocks)} diff blocks resolved"
    checked = sum(len([a for a in added if a and a not in removed])
                  for _, _, added, removed in blocks)
    assert checked >= 200, f"only {checked} added lines checked"
    assert skipped <= 5, (
        f"{skipped} diff blocks resolve to no vendored file; name the file in "
        f"the ### heading or extend _MODIFICATION_ROOTS")
