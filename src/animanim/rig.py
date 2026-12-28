"""Rigs: cels whose drawing is computed from a few numbers."""

from __future__ import annotations

from .cel import Cel


class Rig(Cel):
    """A cel posed by numeric parameters, such as how open an eye is.

    List the parameters in ``params`` with their defaults, and rebuild the child cels from them
    in ``pose``. Each parameter becomes an attribute that ``.animate.set`` can change. ``pose``
    runs only when a parameter has changed.
    """

    params: dict[str, float] = {}

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.tracked = (*type(self).tracked, *self.params)
        for name, value in self.params.items():
            setattr(self, name, float(value))
        self._posed = None

    def set(self, **values: float) -> Rig:
        """Set parameters by name."""
        unknown = set(values) - set(self.params)
        if unknown:
            raise ValueError(
                f"{type(self).__name__} has no parameter {', '.join(sorted(unknown))}. "
                f"It has: {', '.join(self.params)}"
            )
        for name, value in values.items():
            setattr(self, name, float(value))
        return self

    def pose(self) -> None:
        """Rebuild the child cels from the parameters."""
        raise NotImplementedError

    def prepare(self):
        state = tuple(getattr(self, name) for name in self.params)
        if state != self._posed:
            self.pose()
            self._posed = state
