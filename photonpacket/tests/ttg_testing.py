#%%
import numpy as np
import photonpacket as pp
from matplotlib import pyplot as plt
# %%
ttg_dtype = np.dtype([('edge', '>u1'), ('njump', '>u2'),
                     ('njumpT', '>u2'), ('tim', '>u2')])

ttg_dtype_extended = np.dtype([('edge', '>u1'), ('njump', '>u4'),
                     ('njumpT', '>u2'), ('tim', '>u2')])

tim2ns = 12.5

def getframeseries(ttgs, cut=True): 
    nframe = unwrap_timer(ttgs['njump'])
    idxs = np.r_[0, np.repeat(np.arange(len(ttgs)), np.diff(np.r_[0, nframe])), len(ttgs)]
    photons = np.array([ttgs['tim'], ttgs['edge'], ttgs['edge'], ttgs['njumpT']])
    print(photons[0])
    return pp.frameseries(photons.T, idxs, (photons[0].max()+1, photons[1].max()+1), cut=cut) 

def unwrap_timer(tim, type=np.uint16):
    tim = np.array(tim, dtype=np.int32)
    d = np.r_[0, np.diff(tim)]
    d_mod = d % np.iinfo(type).max
    #d_avg = np.mean(d_mod)
    #stop_mask = d_mod > 200*d_avg
    #d_mod[stop_mask] = tim[stop_mask]  
    return np.cumsum(d_mod)

def loadTTG(fname):
    f = open(fname, 'rb')
    data = np.fromfile(f, dtype=ttg_dtype)
    f.close()
    #data['njump'] -= data['njump'][0]
    return data

#%%
fname="/home/michal/data/Exp/EIT_mot/DATA/ttg_test/test0-sr0.ttg"
ttgs = loadTTG(fname)
fs = getframeseries(ttgs, True)
# %%
