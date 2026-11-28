class AgentError(Exception):
    """Base class for all agent errors."""


class ModelLoadError(AgentError):
    """A model file is missing, unreadable, or inconsistent with its config."""


class InputValidationError(AgentError, ValueError):
    """User-supplied input is invalid (message is safe to show in the UI)."""
