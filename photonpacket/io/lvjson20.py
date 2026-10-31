"""LabVIEW json version 20.01 (``other`` block with ROI and ``nf``).

The ``*_autogen`` class was generated from real files with ``tools/lvjson_codegen.py``."""
from .lvsplit import LVSplitBase


class LV2001_autogen(object):
    class LVrcv_ack(object):
        def __init__(self,_data):
            self.ack=_data['ack'] # str
            self.data=_data['data'] # list
    class LVother(object):
        def __init__(self,_data):
            self.seconds_since_1Jan1904=_data['seconds since 1Jan1904'] # str
            self.ROI=_data['ROI'] # list
            self.nf=_data['nf'] # int
    class LVfile_names(object):
        def __init__(self,_data):
            self.positions=_data['positions'] # str
            self.indexes=_data['indexes'] # str
            self.json=_data['json'] # str
        def getAllFiles(self):
            kk='positions,indexes,json'.split(',')
            return [(k,getattr(self,k)) for k in kk]
        
    def __init__(self,_data):
        self.version=_data['version'] # float
        self.rcv_ack=self.LVrcv_ack(_data['rcv_ack'])
        self.other=self.LVother(_data['other'])
        self.file_names=self.LVfile_names(_data['file_names'])
        #dodane
        self.ROI=self.other.ROI


class LV2001(LVSplitBase, LV2001_autogen):
    """Parsed json parameter file; see :class:`~photonpacket.io.lvsplit.LVSplitBase`."""
