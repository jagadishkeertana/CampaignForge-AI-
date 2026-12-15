class RagError(Exception):
    """Base class for all RAG failures that are safe to show to the user."""


class IngestError(RagError):
    pass


class IndexStoreError(RagError):
    pass


class EmbeddingError(RagError):
    pass


class GroundingError(RagError):
    pass
