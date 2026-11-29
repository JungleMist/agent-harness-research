"""L1: observe trajectory evidence and synthesize reusable, evidence-cited lessons."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

from rsi.errors import LLMFailure
from rsi.evidence import Evidence, build_evidence
from rsi.llm import LLMConfig, Sampling, normalize_budget, request_budget
from rsi.schema import MAX_LESSONS, validate_lessons
from rsi.selection import select_lessons
from rsi.session import StructuredSession
from rsi.store import read_json, write_json
from rsi.types import Lesson, LessonPack

_REQUIRED = ("max_excerpts", "max_lessons", "max_excerpt_chars", "context_tokens", "wall_seconds", "thinking")


@dataclass(frozen=True)
class L1Settings:
    max_excerpts: int
    max_lessons: int
    max_excerpt_chars: int
    context_tokens: int
    wall_seconds: int
    thinking: bool
    observation_output_tokens: int = 1200
    synthesis_output_tokens: int = 4096
    max_evidence_ids_per_lesson: int = 3
    output_retries: int = 2
    temperature: float | None = None
    self_consistency: dict | None = None
    reasoning_budget: dict | None = None
    length_fallback: bool = False

    @classmethod
    def from_mapping(cls, options):
        """Validate an observer mapping; ``output_tokens`` is the legacy observation cap."""
        allowed = set(cls.__dataclass_fields__) | {"output_tokens"}
        if not isinstance(options, dict) or not set(_REQUIRED) <= set(options) or set(options) - allowed:
            raise ValueError("Invalid RSI observer fields")
        if type(options["thinking"]) is not bool:
            raise ValueError("RSI observer thinking must be a boolean")
        # Null optional fields (as written by to_dict) mean "not configured".
        options = {key: value for key, value in options.items() if value is not None}
        if "output_tokens" in options:
            if "observation_output_tokens" in options:
                raise ValueError("Use observation_output_tokens or legacy output_tokens, not both")
            options["observation_output_tokens"] = options.pop("output_tokens")
        if "self_consistency" in options:
            sampling = options["self_consistency"]
            if not isinstance(sampling, dict) or sampling.keys() - {"n", "candidate_wall_seconds"}:
                raise ValueError("Invalid observer.self_consistency")
            sampling = options["self_consistency"] = dict(sampling)
            sampling.setdefault("n", 3)
            if type(sampling["n"]) is not int or sampling["n"] < 1:
                raise ValueError("observer.self_consistency.n must be positive")
            if type(options["wall_seconds"]) is not int or options["wall_seconds"] < 1:
                raise ValueError("Invalid observer wall_seconds")
            sampling.setdefault("candidate_wall_seconds", max(1, options["wall_seconds"] // (sampling["n"] + 1)))
            if type(sampling["candidate_wall_seconds"]) is not int or sampling["candidate_wall_seconds"] < 1:
                raise ValueError("Invalid observer candidate_wall_seconds")
            options.setdefault("temperature", 0.7)
            options.setdefault("reasoning_budget", {})
            if sampling["n"] > 1 and (not options["thinking"] or not options["temperature"]):
                raise ValueError("Independent L1 trajectories require thinking and positive temperature")
        if options.get("temperature") is not None:
            Sampling(options["temperature"], 1)
        if options.get("reasoning_budget") is not None:
            options["reasoning_budget"] = normalize_budget(options["reasoning_budget"], observer=True)
            options.setdefault("length_fallback", True)
        if type(options.get("length_fallback", False)) is not bool:
            raise ValueError("observer.length_fallback must be boolean")
        settings = cls(**options)
        if settings.reasoning_budget is not None:
            settings = replace(settings, **{f"{stage}_output_tokens": request_budget(
                settings.reasoning_budget, settings.thinking, stage)[2] for stage in ("observation", "synthesis")})
        integers = ("max_excerpts", "max_lessons", "max_excerpt_chars", "context_tokens", "wall_seconds",
                    "observation_output_tokens", "synthesis_output_tokens", "max_evidence_ids_per_lesson")
        if (any(type(getattr(settings, k)) is not int or getattr(settings, k) < 1 for k in integers)
                or type(settings.output_retries) is not int or settings.output_retries < 0
                or max(settings.observation_output_tokens, settings.synthesis_output_tokens) >= settings.context_tokens):
            raise ValueError("Invalid RSI observer budgets")
        return settings

    @property
    def bounded(self):
        return self.self_consistency is not None or self.reasoning_budget is not None

    def output_tokens(self, stage):
        return getattr(self, f"{stage}_output_tokens")

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class L1Result:
    workdir: Path
    status: str  # "updated" or "skipped_no_evidence"
    pack: LessonPack
    evidence: Evidence
    observations: list


def load_l1_result(workdir):
    """Reload a completed L1 call (its lessons.json is the completion marker)."""
    workdir = Path(workdir)
    record = read_json(workdir / "lessons.json")
    observations = read_json(workdir / "observations.json")
    return L1Result(workdir, record["status"], LessonPack.from_dict(record["pack"]),
                    Evidence.from_dict(read_json(workdir / "evidence.json")), observations["calls"])


class L1:
    """Configured once; ``learn`` is one atomic observation-to-pack call."""

    def __init__(self, llm: LLMConfig, settings, connect, *, probe=True):
        if not isinstance(llm, LLMConfig):
            raise ValueError("L1 requires an LLMConfig")
        settings = settings if isinstance(settings, L1Settings) else L1Settings.from_mapping(settings)
        context = min(settings.context_tokens, llm.max_input_tokens or settings.context_tokens)
        if max(settings.observation_output_tokens, settings.synthesis_output_tokens) >= context:
            raise ValueError("Observer output caps leave no input budget within the model's max_input_tokens")
        self.settings = replace(settings, context_tokens=context)
        self.llm, self.connect = llm, connect
        temperature = llm.temperature if settings.temperature is None else settings.temperature
        self.sampling = Sampling(temperature, llm.top_p)
        if probe and settings.thinking and (settings.reasoning_budget or {}).get("mode") == "vllm":
            llm.verify_reasoning_budget()

    def open_session(self, path, seconds, *, judge=False, resume=False):
        sampling = Sampling(0, 1) if judge else self.sampling
        return StructuredSession(path, self.connect(self.llm, sampling, seconds), settings=self.settings,
                                 resume=resume)

    def learn(self, records, workdir, *, prior: LessonPack | None = None, resume=False, metadata=None) -> L1Result:
        """Raise LLMFailure when the observer cannot produce a valid pack (retain the previous state)."""
        settings = self.settings
        workdir = Path(workdir)
        workdir.mkdir(parents=True, exist_ok=True)
        evidence_path = workdir / "evidence.json"
        if resume and evidence_path.exists():
            evidence = Evidence.from_dict(read_json(evidence_path))
        else:
            evidence = build_evidence(records, max_excerpts=settings.max_excerpts,
                                      max_excerpt_chars=settings.max_excerpt_chars)
            write_json(evidence_path, evidence.to_dict())
        items = evidence.items
        if not items and not evidence.has_model_failure:
            raise ValueError("No scored excerpts or learnable tool errors available for L1")
        categories = evidence.categories
        prior_lessons = []
        if prior is not None:
            prior_lessons = [lesson.to_dict() for lesson in prior.lessons]
            validate_lessons(prior_lessons, prior.evidence_categories, max_lessons=settings.max_lessons)
            for lesson in prior.lessons:
                for ref in lesson.evidence_ids:
                    categories[ref] = prior.evidence_categories[ref]
        if not items:
            status, lessons = "skipped_no_evidence", prior_lessons
            write_json(workdir / "observations.json", {"status": status, "calls": []})
        else:
            status = "updated"

            def generate(session):
                return generate_lessons(session, items, categories, prior_lessons, settings.max_lessons,
                                        settings.max_evidence_ids_per_lesson, evidence.selected_tool_errors)

            if settings.self_consistency is not None:
                identity = {**self.llm.identity(), "sampling": self.sampling.to_dict()}
                lessons = select_lessons(
                    workdir, settings, identity, items, prior_lessons, categories,
                    lambda path, seconds, judge=False: self.open_session(path, seconds, judge=judge, resume=resume),
                    generate)
            else:
                lessons = generate(self.open_session(workdir / "observations.json", settings.wall_seconds,
                                                     resume=resume))
        validate_lessons(lessons, categories, max_lessons=settings.max_lessons)
        pack = LessonPack(tuple(Lesson.from_dict(item) for item in lessons), categories,
                          settings.max_lessons, metadata or {})
        write_json(workdir / "lessons.json", {"status": status, "pack": pack.to_dict(),
                                               "llm": self.llm.identity(), "settings": settings.to_dict()})
        calls = read_json(workdir / "observations.json")["calls"]
        return L1Result(workdir, status, pack, evidence, calls)


def generate_lessons(session, items, categories, prior, max_lessons, max_refs, selected_errors):
    def object_schema(properties):
        return {"type": "object", "properties": properties, "required": list(properties),
                "additionalProperties": False}

    def validate_observation(value):
        if (not isinstance(value, dict) or set(value) != {"observation"} or
                not isinstance(value["observation"], str) or len(value["observation"]) > 400):
            raise ValueError("Expected one observation string of up to 400 characters")

    def validate_synthesis(value):
        if not isinstance(value, dict) or set(value) != {"lessons"}:
            raise ValueError('Expected {"lessons": [...]} with no other fields')
        validate_lessons(value["lessons"], categories, max_lessons=max_lessons)
        if any(len(lesson["evidence_ids"]) > max_refs for lesson in value["lessons"]):
            raise ValueError(f"At most {max_refs} evidence IDs per lesson")

    observations = []
    for item in items:
        tool_error = "kind" in item
        instruction = ("Identify any actionable tool call mistake and how to prevent or recover from it. "
                       "Use the diagnostic and arguments. A tool error can occur even if the task passed. "
                       "If the status is expected or evidence is insufficient, say so."
                       if tool_error else
                       "Describe one observed behavior and its plausible relationship to the verifier outcome.")
        observation = session.ask(instruction + " Return one observation string of at most 400 characters.",
                                  item, object_schema({"observation": {"type": "string", "maxLength": 400}}),
                                  stage="observation", validate=validate_observation)
        observations.append({"id": item["id"], "category": item["category"], **observation})
        if tool_error:
            observations[-1]["kind"] = item["kind"]
    rule_schema = object_schema({
        "condition": {"type": "string", "maxLength": 240},
        "action": {"type": "string", "maxLength": 240},
        "category": {"enum": [None, *sorted({v for v in categories.values() if v is not None})]},
        "evidence_ids": {"type": "array", "minItems": 1, "maxItems": min(max_refs, len(categories)),
                         "items": {"enum": list(categories)}},
    })
    tool_lessons = (
        "For observed tool-call problems, create at least one lesson when the evidence supports an actionable fix. "
        "Cite the corresponding tool-error ID. State when the fix applies and the concrete corrected call, "
        "argument convention, or recovery action. Consolidate repeated causes and avoid guessing APIs. "
        if selected_errors else ""
    )
    result = session.ask(
        f"{tool_lessons}Return a JSON object with a lessons array of up to {max_lessons} reusable rules. Each rule must have "
        "condition and action strings (at most 240 characters each), category (null for global), "
        f"and evidence_ids (at most {max_refs} cited IDs). Avoid workbook-specific values and submission markers. "
        'Use {"lessons": []} if evidence is insufficient. Preserve useful prior lessons within budget.',
        {"previous_lessons": prior, "observations": observations},
        object_schema({"lessons": {"type": "array", "maxItems": max_lessons, "items": rule_schema}}),
        stage="synthesis", validate=validate_synthesis)
    return result["lessons"]


__all__ = ["L1", "L1Result", "L1Settings", "MAX_LESSONS", "load_l1_result", "LLMFailure"]
