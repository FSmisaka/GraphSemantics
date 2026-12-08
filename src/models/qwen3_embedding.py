import torch
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


class Qwen3Embedder:
    def __init__(self, model_path, device, dtype, dimensions, max_length, instruction=""):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left",
                                                        local_files_only=True)
        self.model = AutoModel.from_pretrained(
            model_path, dtype=getattr(torch, dtype), local_files_only=True,
            attn_implementation="sdpa",
        ).requires_grad_(False).eval().to(device)
        assert 0 < dimensions <= self.model.config.hidden_size
        self.device, self.dimensions, self.max_length = device, dimensions, max_length
        self.instruction = instruction

    def tokenize(self, texts):
        if self.instruction:
            texts = [f"Instruct: {self.instruction}\nQuery: {text}" for text in texts]
        return self.tokenizer(texts, max_length=self.max_length, truncation=True)["input_ids"]

    @torch.inference_mode()
    def encode_tokens(self, input_ids, pad_multiple=None):
        batch = self.tokenizer.pad({"input_ids": input_ids}, padding=True,
                                   pad_to_multiple_of=pad_multiple, return_tensors="pt").to(self.device)
        states = self.model(**batch, use_cache=False).last_hidden_state
        # With left padding, the final column is always the last non-padding token.
        return F.normalize(states[:, -1, :self.dimensions].float(), dim=1).cpu()

    def encode(self, texts):
        return self.encode_tokens(self.tokenize(texts))
