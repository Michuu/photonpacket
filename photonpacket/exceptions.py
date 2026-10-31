"""Exceptions raised by photonpacket."""


class InputError(Exception):
    """Invalid input data or arguments."""


class FrameSeriesLenError(InputError):
    """Two frame series that must have the same number of frames do not."""
