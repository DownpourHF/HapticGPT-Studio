"""Optional pinned multilingual text-only encoder. Runtime never downloads files."""

from functools import lru_cache
from pathlib import Path
from typing import Protocol

import numpy as np

from .library import digest_file

MODEL_REPOSITORY = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
MODEL_REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"
MODEL_FILES = {
    "onnx/model_quint8_avx2.onnx": (118453870, "98a01d88b7de996cdea58c32ca71208c09968d143798814b2ea09d3439dc334f"),
    "tokenizer.json": (9081518, "2c3387be76557bd40970cec13153b3bbf80407865484b209e655e5e4729076b8"),
}


class TextEncoder(Protocol):
    version: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one finite unit-length embedding per text."""


class MiniLMEncoder:
    version = "multilingual-minilm-l12-v2-quint8-mean-v1"

    def __init__(self, root: Path, *, threads: int = 2):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        for remote, (size, digest) in MODEL_FILES.items():
            path = root / Path(remote).name
            if not path.is_file() or path.stat().st_size != size or digest_file(path) != digest:
                raise ValueError(f"missing or unverified encoder file: {path.name}")
        if threads < 1:
            raise ValueError("encoder threads must be positive")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(str(root / "model_quint8_avx2.onnx"), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.inputs = {item.name for item in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=128)
        pad_id = self.tokenizer.token_to_id("<pad>")
        if pad_id is None:
            raise ValueError("expected multilingual MiniLM padding token")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="<pad>")
        self.encode_one = lru_cache(maxsize=256)(self._encode_one)

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        encoded = self.tokenizer.encode_batch(texts)
        mask = np.asarray([item.attention_mask for item in encoded], dtype=np.int64)
        data = {"input_ids": np.asarray([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": mask, "token_type_ids": np.zeros(mask.shape, dtype=np.int64)}
        hidden, *_ = self.session.run(None, {key: data[key] for key in self.inputs})
        pooled = (hidden * mask[:, :, None]).sum(axis=1) / np.maximum(mask.sum(axis=1)[:, None], 1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)

    def _encode_one(self, text: str) -> np.ndarray:
        return self._encode_batch([text])[0]

    def encode(self, texts: list[str]) -> np.ndarray:
        if len(texts) == 1:
            return self.encode_one(texts[0])[None, :]
        return np.concatenate([self._encode_batch(texts[i:i + 16]) for i in range(0, len(texts), 16)])
