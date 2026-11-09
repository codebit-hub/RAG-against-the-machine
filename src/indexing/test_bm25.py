import re


def tokenize(text: str) -> list[str]:
    """
    Tokenizer. Splits camelCase, snake_case and non-alpha boundaries.
    Maximizes exact-match recall for code identifiers.
    """

    # Prevent Tokenization Asymentry: OpenAI -> openai and open ai
    # Split on non-alphanum to get primary blocks
    blocks = re.sub(r"[^a-zA-Z0-9]", " ", text).split()

    tokens: list[str] = []

    for block in blocks:
        # Add full block as it is with camelCase words
        tokens.append(block.lower())

        # camelCase split:
        # Find aB matches groups in text and insert space in between
        spaced: str = re.sub(r"([a-z])([A-Z])", r"\1 \2", block)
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

tokens1 = tokenize(raw_code1)
print(f"tokens: {tokens1}")
