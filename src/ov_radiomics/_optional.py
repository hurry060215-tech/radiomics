"""Helpers shared by optional visualizations."""

from typing import Any


def umap_class() -> Any:
    """Resolve UMAP only if an embedding is actually requested."""
    try:
        from umap import UMAP
    except (ImportError, OSError) as error:
        raise ImportError(
            "UMAP needs umap-learn. Install the [embedding] extra on your "
            "ov-radiomics wheel and check its optional dependencies."
        ) from error
    return UMAP
