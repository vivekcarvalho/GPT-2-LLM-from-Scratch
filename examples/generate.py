import torch

from gpt2_llm_from_scratch import GPTModel, load_gpt2_tokenizer
from gpt2_llm_from_scratch.inference import generate_text


GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 128,
    "emb_dim": 256,
    "n_heads": 4,
    "n_layers": 2,
    "drop_rate": 0.1,
    "qkv_bias": False,
}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = load_gpt2_tokenizer()
    model = GPTModel(GPT_CONFIG).to(device)

    prompt = "Hello, today is a beautiful day"
    output_text = generate_text(model, tokenizer, device, prompt, max_new_tokens=20)
    print(output_text)


if __name__ == "__main__":
    main()
