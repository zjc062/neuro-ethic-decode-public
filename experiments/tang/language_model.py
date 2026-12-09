"""Word-level access to the frozen causal language model distributed with Tang et al."""

from pathlib import Path


class TangGPT:
    """Map Tang's word-level stimulus vocabulary to the released transformer.

    Parameters
    ----------
    path : str or pathlib.Path
        Local Hugging Face model directory containing the released weights and config.
    vocab : list of str
        Ordered words from the released vocabulary. Each list index is a model token ID.
    device : str, optional
        PyTorch device for inference.
    """

    def __init__(self, path, vocab, device="cpu"):
        from transformers import AutoModelForCausalLM

        self.vocab = vocab
        self.word2id = {word: index for index, word in enumerate(vocab)}
        self.UNK_ID = self.word2id["<unk>"]
        self.device = device
        self.model = (
            AutoModelForCausalLM.from_pretrained(Path(path), local_files_only=True)
            .to(device)
            .eval()
        )

    def encode(self, words):
        """Return released vocabulary IDs, using the unknown token for unseen words."""
        return [self.word2id.get(word, self.UNK_ID) for word in words]

    def get_story_array(self, words, context_words):
        """Build one right-padded lookahead window per word in a narrative."""
        import torch

        width = context_words + 1
        if len(words) == 0:
            return torch.empty((0, width), dtype=torch.long)
        ids = torch.tensor(self.encode(words) + [self.UNK_ID] * context_words)
        return ids.unfold(0, width, 1).contiguous()

    def get_context_array(self, contexts):
        """Encode a batch of equally long beam contexts for next-word prediction."""
        import torch

        return torch.tensor([self.encode(words) for words in contexts], dtype=torch.long)

    def _forward(self, ids, *, hidden=False):
        import torch

        tokens = ids.to(self.device)
        with torch.no_grad():
            return self.model(
                input_ids=tokens,
                attention_mask=torch.ones_like(tokens, dtype=torch.int32),
                output_hidden_states=hidden,
            )

    def get_hidden(self, ids, layer):
        """Return the chosen hidden state for every word in each context window."""
        return self._forward(ids, hidden=True).hidden_states[layer].detach().cpu().numpy()

    def get_probs(self, ids):
        """Return the next-word probability distribution at each context position."""
        return self._forward(ids).logits.softmax(dim=-1).detach().cpu().numpy()
