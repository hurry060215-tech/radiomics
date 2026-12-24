"""Native domain exceptions. Catch RadiomicsError or the existing ValueError base."""


class RadiomicsError(ValueError):
    """An error reported by the numerical core."""

    code = "radiomics"


class InvalidInputError(RadiomicsError):
    code = "invalid_input"


class GeometryError(RadiomicsError):
    code = "geometry"


class UnsupportedError(RadiomicsError):
    code = "unsupported"


class InputOutputError(RadiomicsError):
    code = "io"


class SchemaError(RadiomicsError):
    code = "schema"


class AlignmentError(RadiomicsError):
    code = "alignment"


class LeakageError(RadiomicsError):
    code = "leakage"


class ConvergenceError(RadiomicsError):
    code = "convergence"


class EmptyResultError(RadiomicsError):
    code = "empty_result"
