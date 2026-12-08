import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


class Qwen3Classifier:
    def __init__(self, model_path, device, dtype, max_new_tokens, do_sample=False, min_shared_prefix=0):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, padding_side="left",
                                                        local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=getattr(torch, dtype), local_files_only=True,
            attn_implementation="sdpa",
        ).requires_grad_(False).eval().to(device)
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.do_sample = do_sample
        self.min_shared_prefix = min_shared_prefix
        self.shared_tokens, self.shared_cache = [], None

    def _prepare_batch(self, prompts):
        sequences = self.tokenizer(prompts, add_special_tokens=False)["input_ids"]
        lengths = list(map(len, sequences))
        common = 0
        if self.min_shared_prefix and len(sequences) > 1:
            for a, b in zip(min(sequences), max(sequences)):
                if a != b:
                    break
                common += 1
            common = min(common, min(lengths) - 1)
        common = common if common >= self.min_shared_prefix else 0
        longest = max(lengths)
        pad = self.tokenizer.pad_token_id
        # Padding follows a reusable prefix. The attention mask assigns real tokens the
        # same rotary positions as ordinary left padding.
        padded = [seq[:common] + [pad] * (longest - n) + seq[common:]
                  for seq, n in zip(sequences, lengths)]
        masks = [[1] * common + [0] * (longest - n) + [1] * (n - common) for n in lengths]
        batch = {"input_ids": torch.tensor(padded, device=self.device),
                 "attention_mask": torch.tensor(masks, device=self.device)}
        if common:
            tokens = sequences[0][:common]
            if tokens != self.shared_tokens:
                pref = batch["input_ids"][:1, :common]
                cache = self.model(pref, use_cache=True, logits_to_keep=1).past_key_values
                assert isinstance(cache, DynamicCache)
                self.shared_tokens = tokens
                self.shared_cache = cache.to_legacy_cache()
            # Decoding appends to a private cache for this batch.
            cache = DynamicCache.from_legacy_cache(self.shared_cache)
            cache.batch_repeat_interleave(len(prompts))
            batch["past_key_values"] = cache
        return batch, lengths

    @torch.inference_mode()
    def generate(self, prompts):
        batch, lengths = self._prepare_batch(prompts)
        outputs = self.model.generate(
            **batch, max_new_tokens=self.max_new_tokens, do_sample=self.do_sample,
            temperature=None, top_p=None, top_k=None,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        new_tokens = outputs[:, batch["input_ids"].size(1):].cpu()
        counts = (new_tokens != self.tokenizer.pad_token_id).sum(dim=1).tolist()
        decoded = self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        return list(zip(decoded, lengths, counts))
