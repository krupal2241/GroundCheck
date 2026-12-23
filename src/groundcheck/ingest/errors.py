from groundcheck.config import ConfigError


class IngestError(ConfigError):
    """A document could not be loaded (unsupported, empty, too large, unreadable)."""
