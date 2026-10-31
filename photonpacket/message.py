"""Progress and status messages, controlled by :mod:`photonpacket.settings`."""
from sys import stdout

from . import settings


def message(text, v, overwrite=None):
    """Print ``text`` if the verbosity setting is at least ``v``.

    With ``overwrite`` (default: ``settings.overwrite``) the text is written
    without a newline so that the next message can replace it.
    """
    if overwrite is None:
        overwrite = settings.overwrite
    if v <= settings.verbose:
        if overwrite:
            stdout.write(text)
            stdout.flush()
        else:
            print(text)


def progress(i):
    """Show a progress counter for item ``i`` (every 1e5/1e4/1e3 items at verbosity 1/2/3)."""
    step = {1: 100000, 2: 10000, 3: 1000}.get(settings.verbose)
    if step and i % step == 0:
        progressmessage('%gk' % (i / 1000))


def progressmessage(text):
    """Print a progress message, in place if ``settings.overwrite``."""
    if settings.overwrite:
        stdout.write('\rprogress=%s' % text)
        stdout.flush()
    else:
        print(text)
