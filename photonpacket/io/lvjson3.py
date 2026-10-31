"""LabVIEW json version 3.05 (``save_params`` with ROI and ``nf``, control parameters list).

The ``*_autogen`` class was generated from real files with ``tools/lvjson_codegen.py``."""
from .lvsplit import LVSplitBase


class LV305_autogen(object):
    class LVsave_params(object):
        def __init__(self,_data):
            self.element_sekwencji=_data['element sekwencji'] # str
            self.krok_sekwencji=_data['krok sekwencji'] # int
            self.poczatek_nazwy=_data['poczatek_nazwy'] # str
            self.ROI=_data['ROI'] # list
            self.nf=_data['nf'] # int
    class LVfile_names(object):
        def __init__(self,_data):
            self.positions=_data['positions'] # str
            self.indexes=_data['indexes'] # str
            self.json=_data['json'] # str
            self.sequence=_data['sequence'] # str
        def getAllFiles(self):
            kk='positions,indexes,json,sequence'.split(',')
            return [(k,getattr(self,k)) for k in kk]
    # dodane            
    class LVctrl_param(object):
        def __init__(self,_data):
            self.ctrl_path=_data['ctrl_path'] # str
            self.Value=_data['Value'] # int
    def __init__(self,_data):
        self.version=_data['version'] # str
        self.ctrl_params=[self.LVctrl_param(e) for e in _data['ctrl_params']] 
        self.save_params=self.LVsave_params(_data['save_params'])
        self.file_names=self.LVfile_names(_data['file_names'])
        self.seconds_since_1Jan1904=_data['seconds since 1Jan1904'] # str
        try:
            self.end=_data['end'] # str
            self.Nph=_data['Nph'] # int
            self.nframes=_data['nframes'] # int
            self.Nf=self.nframes
        except:
            pass
        self.ROI=self.save_params.ROI
        self.ctrl_dict={e.ctrl_path:e.Value for e in self.ctrl_params}


class LV305(LVSplitBase, LV305_autogen):
    """Parsed json parameter file; see :class:`~photonpacket.io.lvsplit.LVSplitBase`."""
