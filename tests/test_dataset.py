from gpt2_llm_from_scratch.data import GPTDataset
from gpt2_llm_from_scratch.tokenizer import load_gpt2_tokenizer


def test_gptdataset_shapes():
    tokenizer = load_gpt2_tokenizer()
    dataset = GPTDataset(
        text="Hello world <|endoftext|>",
        tokenizer=tokenizer,
        context_size=4,
        stride=1,
    )

    assert len(dataset) > 0
    input_ids, output_ids = dataset[0]
    assert input_ids.shape == (4,)
    assert output_ids.shape == (4,)
