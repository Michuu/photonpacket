"""
Shared behaviour of the LabVIEW json sidecars that point to separate
``indexes`` and ``positions`` files (json versions 3.05 and 20.01).
"""
import os

from ..message import message
from .lv import read_split


class LVSplitBase:
    """Mixin for the json parameter classes (``file_names`` with positions/indexes paths)."""

    def pathreplace(self, old, new):
        """Replace ``old`` by ``new`` in every file path stored in the json."""
        for k, v in self.file_names.getAllFiles():
            setattr(self.file_names, k, v.replace(old, new))

    def pathshift(self, path):
        """Re-root the stored paths after the data was moved.

        ``path`` is where the data file lives now.  The trailing part of its
        directory that agrees with the recorded directory (more than 2
        characters) is kept and the differing prefix is replaced.
        """
        d_new = os.path.split(path)[0]
        for _, stored in self.file_names.getAllFiles():
            d_old = os.path.split(stored)[0]
            n = 0
            for a, b in zip(reversed(d_new), reversed(d_old)):
                if a != b:
                    break
                n += 1
            if n > 2 and n < min(len(d_new), len(d_old)):
                self.pathreplace(d_old[:-n], d_new[:-n])
                message('pathshift "%s"->"%s"' % (d_old[:-n], d_new[:-n]), 3, False)
                return
        message('pathshift: no common directory suffix, paths unchanged', 2, False)

    def loadToFile(self, file, path=None, maxframes=-1):
        """Load the ``indexes`` + ``positions`` files named in the json into ``file``."""
        if path:
            self.pathshift(path)
        file.photons, file.idxs = read_split(self.file_names.indexes, self.file_names.positions)
        file.Nframes = len(file.idxs) - 1
        self.list_nph = file.idxs[1:] - file.idxs[:-1]
        file.params = self

    def __getitem__(self, key):
        return self.__dict__[key]
