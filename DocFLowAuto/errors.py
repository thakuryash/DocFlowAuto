"""Errors the operator can see. Messages must not include document text."""


class DocFlowError(Exception):
    """Expected failure while loading, processing, or exporting."""


class LoadError(DocFlowError):
    """A file could not be opened."""


class CompressionError(DocFlowError):
    """An output could not meet its size limit at the minimum quality."""


class ExportError(DocFlowError):
    """Writing an output was refused or failed."""
