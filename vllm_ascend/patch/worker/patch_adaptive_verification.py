# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vllm-ascend project
"""Extend AV's existing TP agreement to the PCP replicas on Ascend."""

from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import unwrap

from vllm.distributed import get_pcp_group, get_tp_group
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.v1.worker.gpu.spec_decode import adaptive_verification


@dataclass(frozen=True)
class AdaptiveVerificationGroup:
    tp_group: GroupCoordinator
    pcp_group: GroupCoordinator

    def broadcast_object(self, obj=None, src: int = 0):
        obj = self.tp_group.broadcast_object(obj, src=src)
        return self.pcp_group.broadcast_object(obj, src=src)

    def broadcast(self, tensor, src: int = 0):
        self.tp_group.broadcast(tensor, src=src)
        return self.pcp_group.broadcast(tensor, src=src)


def get_adaptive_verification_group() -> GroupCoordinator | AdaptiveVerificationGroup:
    tp_group, pcp_group = get_tp_group(), get_pcp_group()
    if pcp_group.world_size == 1:
        return tp_group
    return AdaptiveVerificationGroup(tp_group, pcp_group)


def _has_agreement(method, collective: str) -> bool:
    names = unwrap(method).__code__.co_names
    return "get_tp_group" in names and collective in names


def _install_legacy_agreement(module) -> None:
    """Fill the two agreement hooks missing from older vLLM main snapshots."""
    manager = module.AdaptiveVerificationManager
    get_num_tokens = manager.get_num_tokens
    if not getattr(get_num_tokens, "_ascend_av_agreement", False) and not _has_agreement(
        get_num_tokens, "broadcast_object"
    ):

        @wraps(get_num_tokens)
        def get_agreed_num_tokens(self, *args, **kwargs):
            get_num_tokens(self, *args, **kwargs)
            drafts, non_drafts, budget = self._batch_budget
            budget = module.get_tp_group().broadcast_object(budget, src=0)
            self._batch_budget = drafts, non_drafts, budget
            return sum(non_drafts.values()) + budget

        get_agreed_num_tokens._ascend_av_agreement = True
        manager.get_num_tokens = get_agreed_num_tokens

    reallocate_drafts = manager.reallocate_drafts
    if getattr(reallocate_drafts, "_ascend_av_agreement", False) or _has_agreement(reallocate_drafts, "broadcast"):
        return

    # Scope the kernel hook to reallocation: warmup also calls this kernel but
    # must not add a collective. Context-local state isolates concurrent calls.
    reallocating = ContextVar("ascend_av_reallocating", default=False)
    assign_draft_token_budget = module.assign_draft_token_budget

    @wraps(assign_draft_token_budget)
    def assign_agreed_budget(confidence_probs, idx_mapping, capacities, draft_budget, survival):
        result = assign_draft_token_budget(confidence_probs, idx_mapping, capacities, draft_budget, survival)
        if reallocating.get():
            module.get_tp_group().broadcast(capacities, src=0)
        return result

    @wraps(reallocate_drafts)
    def reallocate_agreed_drafts(self, *args, **kwargs):
        token = reallocating.set(True)
        try:
            return reallocate_drafts(self, *args, **kwargs)
        finally:
            reallocating.reset(token)

    reallocate_agreed_drafts._ascend_av_agreement = True
    module.assign_draft_token_budget = assign_agreed_budget
    manager.reallocate_drafts = reallocate_agreed_drafts


# Keep construction, ranking, compaction and admitted-count D2H upstream-owned.
# Newer vLLM already has both hooks; only its module-local group is rebound.
# Remove the legacy wrappers once all supported vLLM versions have both hooks,
# and the group adapter once upstream agreement includes PCP.
adaptive_verification.get_tp_group = get_adaptive_verification_group
_install_legacy_agreement(adaptive_verification)
