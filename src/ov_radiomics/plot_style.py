"""Publication plot colors and axes-local styling for user-authored figures.

Use the categorical palette for groups, the sequential map for magnitudes, and
the diverging map for signed quantities with a declared neutral midpoint.
"""

from ._style import CATEGORICAL, COLORS, DIVERGING, SEQUENTIAL, style_axes

__all__ = ["CATEGORICAL", "COLORS", "DIVERGING", "SEQUENTIAL", "style_axes"]
