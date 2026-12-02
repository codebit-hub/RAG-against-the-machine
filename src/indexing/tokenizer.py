"""
Tokenizer of chunks: splits up a chunk into search terms
Performs code-aware tokenizing of input chunks
    Removes non-ascii accents from words and converts into lowercase.
    Check against to filter out from search common English filler words.
    Removes last double consonant on roots 'embedd' > 'embed'.
    Removes common plurals and suffixes.
    Performs code-aware and multilingual tokenizing.
        Replaces not '\\w' or ' with space, splits up.
            Preserves verbatim snake_case/camelCase identifiers.
            Removes stopwords, applies light suffix normalization.
            Split acronyms: JSONParser -> JSON Parser.
            Split camelCase & digit->upper: ver2Parse > ver2 Parse.
            Split snake_case: max_model_len -> max model len
        Converts GPT-4 to GPT4 and normalizes for accuracy.
Takes str, returns list of tokens foo.bar/baz -> ['foo', 'bar', 'baz']
"""

import regex as re
import unicodedata


def normalize_for_search(s: str) -> str:
    """Diacritic folding strips accents and converts into lowercase."""

    # Turns 'hǒtel' into unicode 'hu/01tel'
    # Checks each char, ignores accent marks, joins ascii chars only
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))

    return s.casefold()


# FIX: Precompute stopwords once at module import instead of per call.
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "all", "also", "an", "and", "any", "are", "as",
        "at", "be", "been", "being", "but", "by", "can", "could", "did",
        "do", "does", "each", "for", "from", "had", "has", "have",
        "here", "how", "if", "in", "into", "is", "it", "its", "just",
        "may", "might", "more", "most", "must", "no", "not", "of", "on",
        "only", "or", "other", "our", "own", "same", "should", "so",
        "some", "such", "than", "that", "the", "their", "then", "there",
        "these", "they", "this", "those", "to", "too", "very", "was",
        "we", "were", "what", "when", "where", "which", "who", "why",
        "will", "with", "would", "you", "your",
    }
)


def _get_stopwords() -> frozenset[str]:
    """Return common English filler words to filter from search terms."""

    return _STOPWORDS


def _collapse_double_consonant(stem: str) -> str:
    """Collapse doubled trailing consonant after suffix stripping."""

    # Collapse doubled trailing consonants in _light_stem()
    # (embedding → embed, running → run, formatted → format):
    if (
        len(stem) >= 4
        and stem[-1] == stem[-2]
        and stem[-1] not in {"l", "s", "z"}
    ):
        return stem[:-1]
    return stem


def _light_stem(word: str) -> str:
    """Normalize common English plurals and verb suffixes on plain words."""

    if len(word) < 5 or not word.isalpha():
        return word
    # FIX: Strip plural -s before -ing/-ed so 'embeddings' matches 'embed'.
    if (
        len(word) >= 6
        and word.endswith("s")
        and not word.endswith(("ss", "us", "is", "es"))
    ):
        word = word[:-1]
    if word.endswith("ies") and len(word) > 5:
        return f"{word[:-3]}y"
    if word.endswith("ing") and len(word) > 6:
        return _collapse_double_consonant(word[:-3])
    if word.endswith("ed") and len(word) > 5:
        return _collapse_double_consonant(word[:-2])
    if word.endswith("es") and len(word) > 5:
        return word[:-2]
    if word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    """
    Code-aware and multilingual tokenizer.
    Preserves verbatim snake_case/camelCase identifiers, filters English
    stopwords, and applies light suffix normalization to plain words.
    """

    # Round 1: Normalize, light_stem words as blocks
    # Replaces not \w or ' with space, splits up
    blocks: list[str] = re.sub(r"[^\w']", " ", text).split()
    stopwords: frozenset[str] = _STOPWORDS
    tokens: list[str] = []

    for block in blocks:
        block = block.strip("'_")
        if not block:
            continue

        # Verbatim: word as is normalized for search.
        # Identifier: myVariableName and XMLHttpRequest, hello and JSON not.
        # Identifier preserved verbatim w/o normalization and stemming.
        verbatim = normalize_for_search(block)
        is_identifier: bool = "_" in block or (
            any(c.isupper() for c in block[1:])
            and any(c.islower() for c in block)
        )

        # Identifiers use as is, verbatims normalize, stem, and use.
        if is_identifier:
            tokens.append(verbatim)
        elif verbatim not in stopwords:
            tokens.append(_light_stem(verbatim))

        # Split acronyms: JSONParser -> JSON Parser
        spaced = re.sub(r"(\p{Lu}+)(\p{Lu}\p{Ll})", r"\1 \2", block)

        # Split camelCase & digit->upper: version2Parser -> version2 Parser
        spaced = re.sub(r"(\p{Ll}|\p{Nd})(\p{Lu})", r"\1 \2", spaced)

        # Split snake_case: max_model_len -> max model len
        spaced = spaced.replace("_", " ")

        sub_tokens = spaced.split()

        if len(sub_tokens) > 1:
            for sub in sub_tokens:
                norm_sub = normalize_for_search(sub.strip("'"))
                if (
                    norm_sub
                    and norm_sub not in stopwords
                    and norm_sub != verbatim
                ):
                    tokens.append(_light_stem(norm_sub))

    # Round 2:
    # Match boundary: at least 2 ASCII letters hyphon followed by digits
    # e.g. GPT-4 or ABC-123. Both groups joined and normalized.
    # Adds joined word to tokens.
    for match in re.finditer(r"\b([A-Za-z]{2,})-(\d+)\b", text):
        joined = normalize_for_search(
            f"{match.group(1)}{match.group(2)}"
        )
        if joined not in tokens:
            tokens.append(joined)

    # Returns list of valid tokens: ['myvariable', 'my', 'variable']
    return tokens


def main() -> None:

    print("--- 1. Testing Code-Aware Tokenizer  ---")
    raw_code1 = "GPT-4"
    raw_code2 = "foo2bar"
    raw_code3 = "myVariableName"
    raw_code4 = "__snake_case____"
    raw_code5 = "foo.bar/baz-dash+plus"
    raw_code6 = "XMLHttpRequest"
    raw_code7 = "JSONParser"
    raw_code8 = "fooBARBaz"
    raw_code9 = "can't"
    raw_code10 = "naïve café"
    raw_code11 = "version2Parser"
    raw_code12 = "🙂 emoji"
    raw_code13 = "téjčŠkodíář"

    raw_code14 = ""
    raw_code15 = "šúúú2kůň"
    raw_code16 = "můjHezkýKůň"
    raw_code17 = "__můj_kůň____"
    raw_code18 = "mujkun.bar/můj-kůň+plus"
    raw_code19 = "XMLHttpRequest"
    raw_code20 = "JSONПарсер"
    raw_code21 = "мойБАРБаз"
    raw_code22 = "can't"
    raw_code23 = "naïve café"
    raw_code24 = "УжасMůjKůň"
    raw_code25 = "🙂 emoji"
    raw_code26 = "ГдеТвой_МОЙДом"

    tokens1 = tokenize(raw_code1)
    tokens2 = tokenize(raw_code2)
    tokens3 = tokenize(raw_code3)
    tokens4 = tokenize(raw_code4)
    tokens5 = tokenize(raw_code5)
    tokens6 = tokenize(raw_code6)
    tokens7 = tokenize(raw_code7)
    tokens8 = tokenize(raw_code8)
    tokens9 = tokenize(raw_code9)
    tokens10 = tokenize(raw_code10)
    tokens11 = tokenize(raw_code11)
    tokens12 = tokenize(raw_code12)
    tokens13 = tokenize(raw_code13)

    tokens14 = tokenize(raw_code14)
    tokens15 = tokenize(raw_code15)
    tokens16 = tokenize(raw_code16)
    tokens17 = tokenize(raw_code17)
    tokens18 = tokenize(raw_code18)
    tokens19 = tokenize(raw_code19)
    tokens20 = tokenize(raw_code20)
    tokens21 = tokenize(raw_code21)
    tokens22 = tokenize(raw_code22)
    tokens23 = tokenize(raw_code23)
    tokens24 = tokenize(raw_code24)
    tokens25 = tokenize(raw_code25)
    tokens26 = tokenize(raw_code26)

    print(f"tokens1: {raw_code1} -> {tokens1}")
    print(f"tokens2: {raw_code2} -> {tokens2}")
    print(f"tokens3: {raw_code3} -> {tokens3}")
    print(f"tokens4: {raw_code4} -> {tokens4}")
    print(f"tokens5: {raw_code5} -> {tokens5}")
    print(f"tokens6: {raw_code6} -> {tokens6}")
    print(f"tokens7: {raw_code7} -> {tokens7}")
    print(f"tokens8: {raw_code8} -> {tokens8}")
    print(f"tokens9: {raw_code9} -> {tokens9}")
    print(f"tokens10: {raw_code10} -> {tokens10}")
    print(f"tokens11: {raw_code11} -> {tokens11}")
    print(f"tokens12: {raw_code12} -> {tokens12}")
    print(f"tokens13: {raw_code13} -> {tokens13}\n")

    print(f"tokens14: {raw_code14} -> {tokens14}")
    print(f"tokens15: {raw_code15} -> {tokens15}")
    print(f"tokens16: {raw_code16} -> {tokens16}")
    print(f"tokens17: {raw_code17} -> {tokens17}")
    print(f"tokens18: {raw_code18} -> {tokens18}")
    print(f"tokens19: {raw_code19} -> {tokens19}")
    print(f"tokens20: {raw_code20} -> {tokens20}")
    print(f"tokens21: {raw_code21} -> {tokens21}")
    print(f"tokens22: {raw_code22} -> {tokens22}")
    print(f"tokens23: {raw_code23} -> {tokens23}")
    print(f"tokens24: {raw_code24} -> {tokens24}")
    print(f"tokens25: {raw_code25} -> {tokens25}")
    print(f"tokens26: {raw_code26} -> {tokens26}")


if __name__ == "__main__":
    main()
