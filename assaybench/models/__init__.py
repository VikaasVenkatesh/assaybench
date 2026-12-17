"""Model access behind one small interface, so adding a provider is one class."""

from assaybench.models.base import (
    ModelClient,
    ModelReply,
    ToolCall,
    ToolOutcome,
    Usage,
    build_model,
)
from assaybench.models.fake import FakeModel

__all__ = [
    "FakeModel",
    "ModelClient",
    "ModelReply",
    "ToolCall",
    "ToolOutcome",
    "Usage",
    "build_model",
]
