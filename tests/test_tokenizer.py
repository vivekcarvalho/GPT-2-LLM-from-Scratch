from gpt2_llm_from_scratch.tokenizer import SimpleTokenizerV2


def test_simple_tokenizer_v2_unknown_tokens():
    vocab = {"Hello": 0, ",": 1, "world": 2, "!": 3, "|<UNK>|": 4}
    tokenizer = SimpleTokenizerV2(vocab=vocab)
    encoded = tokenizer.encode("Hello unknown world!")

    assert encoded[0] == 0
    assert encoded[1] == 4
    assert encoded[-1] == 3
    assert "Hello" in tokenizer.decode(encoded)
