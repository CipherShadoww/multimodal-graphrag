"""Multimodal GraphRAG Assistant."""
import os

# macOS + pip wheels: torch and faiss each bundle their own OpenMP runtime (libomp).
# 1) Loading faiss's first makes CLIP/Whisper forward passes segfault -> import torch first.
# 2) A faiss code path that lazily initialises its OpenMP aborts with "OMP: Error #15"
#    (duplicate libomp) -> allow the duplicate. Standard workaround; Linux/conda builds that
#    share one libomp don't need it. Results are covered by the test-suite (93 tests).
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch  # noqa: E402,F401
