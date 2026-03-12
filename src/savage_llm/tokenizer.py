from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer


class SavageTokenizer:
    def __init__(self, tokenizer: Tokenizer):
        self._tokenizer = tokenizer

    @classmethod
    def load(cls, path: str | Path) -> "SavageTokenizer":
        tok = Tokenizer.from_file(str(path))
        return cls(tok)

    def save(self, path: str | Path) -> None:
        self._tokenizer.save(str(path))

    @property
    def vocab_size(self) -> int:
        return self._tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> int | None:
        return self._tokenizer.token_to_id(token)

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        bos_token: str = "<bos>",
        eos_token: str = "<eos>",
    ) -> list[int]:
        ids = list(self._tokenizer.encode(text).ids)
        if add_bos:
            bos_id = self.token_to_id(bos_token)
            if bos_id is None:
                raise ValueError(f"Missing BOS token {bos_token!r} in tokenizer.")
            ids = [bos_id] + ids
        if add_eos:
            eos_id = self.token_to_id(eos_token)
            if eos_id is None:
                raise ValueError(f"Missing EOS token {eos_token!r} in tokenizer.")
            ids.append(eos_id)
        return ids

    def decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids, skip_special_tokens=True)

