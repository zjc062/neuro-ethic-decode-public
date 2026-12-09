"""Score text continuations with frozen GPT-2 on a split-specific candidate menu."""

import numpy as np

from . import read_scoring_settings


class FrozenScorer:
    """Score a supplied candidate menu with a local frozen GPT-2 model.

    Parameters
    ----------
    snapshot : str or pathlib.Path
        Local GPT-2 snapshot with tokenizer and model weights.
    device : str
        Torch inference device.
    batch_size : int
        Maximum number of candidate continuations in a model batch.

    Attributes
    ----------
    tokenizer : transformers.PreTrainedTokenizerBase
        Tokenizer paired with the local checkpoint.
    model : transformers.GPT2LMHeadModel
        Frozen language model in evaluation mode.

    Notes
    -----
    The reference uses Transformers 4.57.6 with its GPT-2 dynamic cache,
    eager attention and float32 logits. All tokenizer and model files must
    already be present in the snapshot directory.
    """

    def __init__(self, snapshot, device="cuda", batch_size=None):
        import torch
        from transformers import AutoTokenizer, GPT2LMHeadModel

        settings = read_scoring_settings()
        self.context_tokens = settings["context_tokens"]
        self.batch_size = (
            settings["scoring_batch_size"] if batch_size is None else batch_size
        )
        if type(self.context_tokens) is not int or self.context_tokens < 1:
            raise ValueError("context_tokens must be a positive integer")
        if type(self.batch_size) is not int or self.batch_size < 1:
            raise ValueError("scoring_batch_size must be a positive integer")
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        self.model = (
            GPT2LMHeadModel.from_pretrained(
                snapshot,
                local_files_only=True,
                torch_dtype=torch.float32,
                attn_implementation="eager",
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        self.device = device
        torch.backends.cuda.matmul.allow_tf32 = False
        self.max_length = self.model.config.n_positions

    def tokens(self, prefix, candidates):
        """Tokenize the fixed prefix and every full candidate continuation.

        Parameters
        ----------
        prefix : str
            Previously completed context text, truncated to the configured context length.
        candidates : sequence of str
            Ordered answer menu. A single leading space is added to each text.

        Returns
        -------
        tuple of lists
            BOS-prefixed history token IDs and one untruncated token ID list per answer.
        """
        tokenizer = self.tokenizer
        history = tokenizer.encode(prefix.strip(), add_special_tokens=False)[
            -self.context_tokens :
        ]
        past = [tokenizer.eos_token_id] + history
        choices = [
            tokenizer.encode(" " + text, add_special_tokens=False) for text in candidates
        ]
        if any(not row or len(past) + len(row) > self.max_length for row in choices):
            raise ValueError("Empty or overlength candidate; no silent target truncation")
        return past, choices

    def score(self, prefix, candidates, cached=True):
        """Compute summed continuation-token log probabilities without EOS.

        Parameters
        ----------
        prefix : str
            Historically available context; an empty string gives the prior.
        candidates : sequence of str
            Ordered candidate menu.
        cached : bool
            Reuse the GPT-2 prefix cache across the candidate continuations.

        Returns
        -------
        numpy.ndarray
            Log scores in nats, shape (candidates,), ordered as supplied.
        """
        torch = self.torch
        from transformers import DynamicCache

        past, choices = self.tokens(prefix, candidates)
        result = np.empty(len(choices), dtype=np.float64)
        with torch.inference_mode():
            if not cached:
                for start in range(0, len(choices), self.batch_size):
                    rows = choices[start : start + self.batch_size]
                    width = max(len(past) + len(row) for row in rows)
                    x = torch.full(
                        (len(rows), width),
                        self.tokenizer.eos_token_id,
                        device=self.device,
                    )
                    attention = torch.zeros_like(x)
                    for index, row in enumerate(rows):
                        tokens = past + row
                        x[index, : len(tokens)] = torch.tensor(tokens, device=self.device)
                        attention[index, : len(tokens)] = 1
                    logits = self.model(
                        x, attention_mask=attention, use_cache=False
                    ).logits
                    for index, row in enumerate(rows):
                        logp = logits[
                            index, len(past) - 1 : len(past) + len(row) - 1
                        ].log_softmax(-1)
                        ids = torch.tensor(row, device=self.device)
                        result[start + index] = (
                            logp.gather(1, ids[:, None]).double().sum().item()
                        )
                return result
            x = torch.tensor([past], device=self.device)
            initial = self.model(
                x, attention_mask=torch.ones_like(x), use_cache=True, logits_to_keep=1
            )
            first = initial.logits[0, -1].log_softmax(-1)
            result[:] = (
                first[torch.tensor([row[0] for row in choices], device=self.device)]
                .double()
                .cpu()
                .numpy()
            )
            cache = initial.past_key_values.to_legacy_cache()
            remaining = [index for index, row in enumerate(choices) if len(row) > 1]
            for start in range(0, len(remaining), self.batch_size):
                indices = remaining[start : start + self.batch_size]
                rows = [choices[index] for index in indices]
                width = max(len(row) - 1 for row in rows)
                suffix = torch.full(
                    (len(rows), width), self.tokenizer.eos_token_id, device=self.device
                )
                mask = torch.zeros(
                    (len(rows), len(past) + width), dtype=torch.long, device=self.device
                )
                mask[:, : len(past)] = 1
                for index, row in enumerate(rows):
                    suffix[index, : len(row) - 1] = torch.tensor(
                        row[:-1], device=self.device
                    )
                    mask[index, len(past) : len(past) + len(row) - 1] = 1
                expanded = tuple(
                    (k.repeat(len(rows), 1, 1, 1), v.repeat(len(rows), 1, 1, 1))
                    for k, v in cache
                )
                output = self.model(
                    suffix,
                    attention_mask=mask,
                    past_key_values=DynamicCache.from_legacy_cache(expanded),
                    use_cache=True,
                )
                for index, row in enumerate(rows):
                    logp = output.logits[index, : len(row) - 1].log_softmax(-1)
                    ids = torch.tensor(row[1:], device=self.device)
                    result[indices[index]] += (
                        logp.gather(1, ids[:, None]).double().sum().item()
                    )
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite LM scores")
        return result
