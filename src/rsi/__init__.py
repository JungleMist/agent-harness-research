"""Recursive self-improvement methods (strategy axis), independent of any harness or benchmark.

Input: ``TrajectoryRecord`` (one ATIF file plus task metadata per attempt).
Methods: ``L1.learn`` (observe evidence, synthesize lessons) and ``L2.evolve`` (coach-proposed
state updates, validated and selected). Both are configured once with a validated ``LLMConfig``
and an injected ``ClientFactory``; L2 also takes an injected ``CoachRunner``.
Output: ``AgentState`` / ``LessonPack`` structured data. Applying them to an agent, scheduling
rounds and choosing which records to learn from belong to the caller.
"""
from rsi.errors import CoachFailure, LLMFailure, RSIError
from rsi.evidence import Evidence, build_evidence
from rsi.inputs import OUTCOMES, TrajectoryRecord
from rsi.l1 import L1, L1Result, L1Settings, load_l1_result
from rsi.l2 import COACH_INSTRUCTION, L2, CoachJob, CoachRunner, L2Result, L2Settings
from rsi.llm import ChatClient, ClientFactory, Completion, LLMConfig, Sampling
from rsi.schema import SLOTS
from rsi.types import AgentState, AppliedLesson, Guidance, GuidanceBlock, Lesson, LessonPack

__all__ = [
    "AgentState", "AppliedLesson", "COACH_INSTRUCTION", "ChatClient", "ClientFactory", "CoachFailure", "CoachJob",
    "CoachRunner", "Completion", "Evidence", "Guidance", "GuidanceBlock", "L1", "L1Result", "L1Settings", "L2",
    "L2Result", "L2Settings", "LLMConfig", "LLMFailure", "Lesson", "LessonPack", "OUTCOMES", "RSIError", "SLOTS",
    "Sampling", "TrajectoryRecord", "build_evidence", "load_l1_result",
]
