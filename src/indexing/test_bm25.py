import re
import unicodedata


def tokenize(text: str) -> list[str]:
    """
    Tokenizer. Splits camelCase, snake_case and non-alpha boundaries.
    Maximizes exact-match recall for code identifiers.
    """

    # Normalize diacritics: café -> cafe
    normalized = unicodedata.normalize("NFKD", text)
    ascii_text = normalized.encode("ASCII", "ignore").decode("utf-8")

    # Prevent Tokenization Asymentry: OpenAI -> openai and open ai
    # Preserve alphanum and apostroph, replace rest with ' ', split()
    blocks = re.sub(r"[^a-zA-Z0-9']", " ", ascii_text).split()

    tokens: list[str] = []

    for block in blocks:
        # Strip stray formatting apostrophes (py strings)
        clean_block = block.strip("'").lower()
        if not clean_block:
            continue

        # Add full block as it is with camelCase words
        tokens.append(clean_block)

        # Handle acronyms before camelCase (JSONParser)
        spaced: str = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", block)

        # camelCase split
        # Find aB matches groups in text and insert space in between
        spaced: str = re.sub(r"([a-z])([A-Z])", r"\1 \2", spaced)

        sub_tokens = spaced.lower().split()

        # if the block contained camelCase, add those pieces
        if len(sub_tokens) > 1:
            tokens.extend(sub_tokens)

    return tokens



print("--- 1. Testing Code-Aware Tokenizer ---")
raw_code1 = ""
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

print(f"tokens: {tokens1}")
print(f"tokens: {tokens2}")
print(f"tokens: {tokens3}")
print(f"tokens: {tokens4}")
print(f"tokens: {tokens5}")
print(f"tokens: {tokens6}")
print(f"tokens: {tokens7}")
print(f"tokens: {tokens8}")
print(f"tokens: {tokens9}")
print(f"tokens: {tokens10}")
print(f"tokens: {tokens11}")
print(f"tokens: {tokens12}")
print(f"tokens: {tokens13}")
