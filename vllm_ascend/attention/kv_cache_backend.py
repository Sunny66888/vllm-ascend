# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from typing import Generic, TypeVar, cast

from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import KVCacheSpec

_Spec = TypeVar("_Spec", bound=KVCacheSpec)


class KVCacheBackend(Generic[_Spec]):
    """Ascend cache layout mixin. By default, components share each block."""

    @classmethod
    def uses_contiguous_cache_components(cls, spec: _Spec) -> bool:
        return False

    @staticmethod
    def for_backend(backend: type[AttentionBackend]) -> type[KVCacheBackend]:
        """Resolve the layout interface without replacing the attention backend."""
        # Upstream backends may omit the hook. Older plugins used a class boolean.
        hook = getattr(backend, "uses_contiguous_cache_components", None)
        if hook is None or hook is False:
            return KVCacheBackend
        if hook is True:
            return ContiguousKVCacheBackend
        return cast(type[KVCacheBackend], backend)


class ContiguousKVCacheBackend(KVCacheBackend[KVCacheSpec]):
    """Store each component contiguously across all blocks of a layer."""

    @classmethod
    def uses_contiguous_cache_components(cls, spec: KVCacheSpec) -> bool:
        return True
