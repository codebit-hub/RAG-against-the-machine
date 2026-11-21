"""
Syntax-aware chunking for corpus files
    Validate params: max_size and overlap.
    Split text into splits based on regex.
    Chunking:
    Cut up a large split into max_size chunks.
    Accumulate smaller chunks up to max_size.
    Roll back by overlap and start at lowest nearest split point.
"""

import re


def _validate_params(max_size: int, overlap: int) -> tuple[int, int]:
    """Sanitizes chunking paramters: max_size, overlap."""

    # max_size and overal can't be negative.
    # Enforce subject default for max_size
    if max_size < 1:
        max_size = 2000
        print("Max_size can't be nagative or '0'; Clamping to '2000'.")

    if overlap < 0:
        overlap = 0
        print("Overlap can't be negative; Clamping to '0'.")

    # overlap can't be creater than max_size; it causes infinit looping
    if overlap >= max_size:
        overlap = 0
        print("Overlap can't be greater than max_size. Clamping to '0'.")

    return max_size, overlap


def _get_splits(text: str, pattern: str) -> list[int]:
    """Returns a sorted list of char indices where split occur."""

    splits = [0]

    # re.finditer returns Match object, containing:
    # <re.Match object; span=(9, 10), match='\n'>

    for match in re.finditer(pattern, text):
        splits.append(match.start())

    # adds the very end of the file as possible cut match

    splits.append(len(text))

    # remove duplicates and sort for progression
    # [0, 6, 16, 26, 36, 46, 56, 60]

    return sorted(list(set(splits)))


def _build_chunks(
        text: str, splits: list[int], max_size: int, overlap: int
) -> list[tuple[int, int]]:
    """Constructs chunks using semantic split points and overlap."""

    # Validate max_size and overlap
    max_size, overlap = _validate_params(max_size, overlap)

    # Build chunks
    chunks: list[tuple[int, int]] = []
    text_len = len(text)

    # return if text is empty
    if text_len == 0:
        return chunks

    i = 0
    while i < len(splits) - 1:
        start_idx = splits[i]
        end_idx = splits[i + 1]

        # Check: if a semnantic block is larger than cut's max_size,
        # hard-slice the chunk to respect max_size limit

        if end_idx - start_idx > max_size:
            sub_start = start_idx
            while sub_start < end_idx:
                sub_end = min(sub_start + max_size, end_idx)

                # -1 make EOF inclusive
                new_end = sub_end - 1
                # Ensure next chunk sub_end is larger than previous chunk
                if not chunks or sub_end - 1 > chunks[-1][1]:
                    chunks.append((sub_start, new_end))

                if sub_end == end_idx:
                    break

                # the next hard slice steps back for overlap
                sub_start = sub_end - overlap

            i += 1
            continue

        # Check: if multiple chunks go into cut's max_size
        # Accumulate chunks up to cut's max_size

        curr_end = end_idx
        next_i = i + 1

        while next_i < len(splits) - 1:
            candidate_end = splits[next_i + 1]
            if candidate_end - start_idx <= max_size:
                curr_end = candidate_end
                next_i += 1
            else:
                break

        new_end = curr_end - 1

        # Check new_end is further than curr_end
        if not chunks or new_end > chunks[-1][1]:
            chunks.append((start_idx, new_end))
        else:
            # Forsing forward progression to escape subsets
            i += 1
            continue

        # Determine semantic overlap: find the split point
        # closest to (curr_end - overlap) to start next chunk

        target_start = curr_end - overlap
        overlap_i = next_i
        while overlap_i > i and splits[overlap_i] > target_start:
            overlap_i -= 1

        # Guarantee forward progression to avoid infinite loops
        if overlap_i == i:
            overlap_i = i + 1

        i = overlap_i

    return chunks


def _get_md_sections(text: str, max_size: int) -> list[tuple[int, int]]:
    """Split Markdown into heading-bounded ranges, ignoring code fences."""
    boundaries = [0]
    pos = 0
    in_fence = False

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
        elif (
            not in_fence
            and pos > 0
            and re.match(r"^#{1,3} ", line) is not None
        ):
            boundaries.append(pos)
        pos += len(line)

    boundaries.append(len(text))

    sections: list[tuple[int, int]] = []
    for idx in range(len(boundaries) - 1):
        sec_start = boundaries[idx]
        sec_end = boundaries[idx + 1]
        if sec_end <= sec_start:
            continue
        # Merge tiny leading sections (e.g. bare titles) into the next
        if (
            sections
            and (sections[-1][1] - sections[-1][0]) < 200
            and (sec_end - sections[-1][0]) <= max_size
        ):
            sections[-1] = (sections[-1][0], sec_end)
        else:
            sections.append((sec_start, sec_end))

    return sections


def chunk_markdown(
        text: str, max_size: int = 2000, overlap: int = 200
) -> list[tuple[int, int]]:
    """
    .md chunking. Respects heading boundaries (#/##/###) and falls back
    to paragraph splitting inside oversized sections.
    """
    max_size, overlap = _validate_params(max_size, overlap)
    if not text:
        return []

    chunks: list[tuple[int, int]] = []
    for sec_start, sec_end in _get_md_sections(text, max_size):
        if sec_end - sec_start <= max_size:
            chunks.append((sec_start, sec_end - 1))
        else:
            sub_text = text[sec_start:sec_end]
            sub_splits = _get_splits(sub_text, r"\n\n+|\n(?=#+ )")
            sub_chunks = _build_chunks(
                sub_text, sub_splits, max_size, overlap
            )
            for sub_s, sub_e in sub_chunks:
                chunks.append((sec_start + sub_s, sec_start + sub_e))

    return chunks


def chunk_python(
        text: str, max_size: int = 2000, overlap: int = 200
) -> list[tuple[int, int]]:
    """.py chunking. Splits on class, def, async def."""

    pattern = r"\n(?=class |def |async def )"
    splits = _get_splits(text, pattern)
    chunks = _build_chunks(text, splits, max_size, overlap)
    # print(f"splits: {splits}")

    return chunks


def chunk_fallback(
        text: str, max_size: int = 2000, overlap: int = 200
) -> list[tuple[int, int]]:
    """Fallback for .txt, .c, .cuda, .log. Splits on \\n."""

    pattern = r"\n"
    splits = _get_splits(text, pattern)
    chunks = _build_chunks(text, splits, max_size, overlap)
    # print(f"splits: {splits}")

    return chunks


def chunk_text(
        text: str,
        ext: str,
        max_size: int = 2000,
        overlap: int = 200
) -> list[tuple[int, int, str]]:
    """Routes to main.py approprate syntax-aware chunker."""

    if ext == ".py":
        boundaries = chunk_python(text, max_size, overlap)
    elif ext == ".md":
        boundaries = chunk_markdown(text, max_size, overlap)
    else:
        boundaries = chunk_fallback(text, max_size, overlap)

    # Extract text snippet for tokenizer called from main.py
    chunks = []
    for start, end in boundaries:
        chunk_str = text[start:end + 1]
        chunks.append((start, end, chunk_str))

    return chunks


def main() -> None:
    """Tests distinct chunking strategies."""

    py_text = (
        "import os\n\n"
        "def func_one():\n"
        "    print('Short function')\n\n"
        "def func_two():\n"
        "    print('This function is slightly longer')\n"
        "    return True\n\n"
        "class MyClass:\n"
        "    def __init__(self):\n"
        "        pass\n"
    )

    md_text = (
        "# RAG Architecture\n"
        "This project builds an inverted index.\n\n"
        "## Vector Search\n\n"
        "Semantic similarity uses cosine distance."
    )

    c_text = (
        "int main() {\n"
        "    return 0;\n"
        "}\n"
        "void setup() {\n"
        "    init();\n"
        "}"
    )

    txt_text = (
            "text1\ntext2\ntext3\ntext4\ntext5\ntext6\ntext7\n"
            "text8\ntext9_text10\ntext11_text12\ntext13\ntext14\n"
            "text15\ntext16\ntext17\ntext18\ntext19\ntext20\n"
    )

    print("--- Python Chunking Test ---")

    print("\n--- .txt / Fallback Chunking Test ---")
    max_size: int = 10
    overlap: int = 0
    txt_chunks = chunk_fallback(txt_text, max_size, overlap)
    print(f"txt_chunks: {txt_chunks}")
    print(f"max_size={max_size}, overlap={overlap}")
    print("chunks:")
    for i, (start, end) in enumerate(txt_chunks):
        snippet = txt_text[start:end + 1].replace("\n", "\\n")
        print(f"Chunk {i + 1} [{start}:{end}]: {snippet}")

    print("\n--- .py / Python Chunking Test ---")
    max_size = 10
    overlap = 0
    py_chunks = chunk_python(py_text, max_size, overlap)
    print(f"py_chunks: {py_chunks}")
    print(f"max_size={max_size}, overlap={overlap}")
    print("chunks:")
    for i, (start, end) in enumerate(py_chunks):
        snippet = py_text[start:end + 1].replace("\n", "\\n")
        print(f"Chunk {i + 1} [{start}:{end}]: {snippet}")

    print("\n--- Markdown Chunking Test ---")
    max_size = 10
    overlap = 0
    md_chunks = chunk_markdown(md_text, max_size, overlap)
    print(f"md_chunks: {md_chunks}")
    print(f"max_size={max_size}, overlap={overlap}")
    print("chunks:")
    for i, (start, end) in enumerate(md_chunks):
        snippet = md_text[start:end + 1].replace("\n", "\\n")
        print(f"Chunk {i + 1} [{start}:{end}]: {snippet}")

    print("\n--- C++ / Fallback Chunking Test ---")
    max_size = 10
    overlap = 0
    c_chunks = chunk_fallback(c_text, max_size, overlap)
    print(f"c_chunks: {c_chunks}")
    print(f"max_size={max_size}, overlap={overlap}")
    print("chunks:")
    for i, (start, end) in enumerate(c_chunks):
        snippet = c_text[start:end + 1].replace("\n", "\\n")
        print(f"Chunk {i + 1} [{start}:{end}]: {snippet}")


if __name__ == "__main__":
    main()
