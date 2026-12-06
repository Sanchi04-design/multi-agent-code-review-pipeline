"""Turn a unified diff into line-numbered text for the reviewer LLM.

Parsing is done by the `unidiff` library. This module only adds two things Phase 1 needs:
- ``format_for_review``: the diff with new-file line numbers shown, so the LLM can copy
  line numbers instead of counting them.
- ``visible_lines``: which new-file lines each file shows (added or context), to
  sanity-check the line numbers in LLM findings.
"""

from unidiff.patch import PatchedFile, PatchSet


def parse_diff(diff_text: str) -> list[PatchedFile]:
    """Parse a unified diff. Binary files are dropped: there is no text to review.

    Raises ``unidiff.UnidiffParseError`` if a hunk is malformed.
    """
    return [f for f in PatchSet(diff_text) if not f.is_binary_file]


def _status(file: PatchedFile) -> str:
    if file.is_added_file:
        return "added"
    if file.is_removed_file:
        return "deleted"
    return "modified"


def format_for_review(files: list[PatchedFile]) -> str:
    """Render files as review text, each line prefixed with its new-file line number.

    Removed lines have no number (they don't exist in the new file). Deleted files are
    shown as a header only, since nothing in them can be pointed at in the new code.
    """
    out: list[str] = []
    for file in files:
        out.append(f"### {file.path} ({_status(file)})")
        if file.is_removed_file:
            continue
        for hunk in file:
            header = (
                f"@@ -{hunk.source_start},{hunk.source_length} "
                f"+{hunk.target_start},{hunk.target_length} @@ {hunk.section_header}"
            )
            out.append(header.rstrip())
            for line in hunk:
                if not (line.is_added or line.is_removed or line.is_context):
                    continue  # skips "\ No newline at end of file" markers
                number = "" if line.target_line_no is None else str(line.target_line_no)
                code = line.value.rstrip("\n")
                out.append(f"{number:>5} {line.line_type} {code}")
        out.append("")
    return "\n".join(out)


def visible_lines(files: list[PatchedFile]) -> dict[str, set[int]]:
    """Map each file path to the new-file line numbers shown in its hunks.

    That is added and context lines. Removed lines have no new-file number, so they are
    never included; a deleted file maps to an empty set.
    """
    return {
        file.path: {
            line.target_line_no
            for hunk in file
            for line in hunk
            if (line.is_added or line.is_context) and line.target_line_no is not None
        }
        for file in files
    }
