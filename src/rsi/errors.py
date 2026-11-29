"""Failure types. Configuration and input errors remain ValueError."""


class RSIError(RuntimeError):
    """Base class for recoverable RSI method failures."""


class LLMFailure(RSIError):
    """A model, response-format or budget failure; callers may retain the previous state."""


class CoachFailure(RSIError):
    """The injected coach runner could not complete a trial (infrastructure, not a rejection)."""
