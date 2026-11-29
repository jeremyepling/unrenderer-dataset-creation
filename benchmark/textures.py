"""Visibility ray helper for labeled captures."""
import numpy as np

def clear_rays(positions,eye,starts):
    """Walk each ray from just outside the face until it exits the building bounds."""
    coords=np.array(sorted(positions))
    low=coords.min(0); high=coords.max(0)
    solid=np.zeros(high-low+1,bool)
    solid[tuple((coords-low).T)]=True
    direction=eye-starts
    sign=np.sign(direction).astype(int)
    xyz=np.floor(starts).astype(int)
    delta=np.full(direction.shape,np.inf)
    np.divide(1.,np.abs(direction),out=delta,where=direction!=0)
    boundary=xyz+(sign>0)
    distance=np.full(direction.shape,np.inf)
    np.divide(boundary-starts,direction,out=distance,where=direction!=0)
    visible=np.ones(len(starts),bool)
    active=np.arange(len(starts))
    while len(active):
        active=active[((xyz[active]>=low)&(xyz[active]<=high)).all(1)]
        occupied=solid[tuple((xyz[active]-low).T)]
        visible[active[occupied]]=False
        active=active[~occupied]
        axes=distance[active].argmin(1)
        nearer=distance[active,axes]<1
        active,axes=active[nearer],axes[nearer]
        xyz[active,axes]+=sign[active,axes]
        distance[active,axes]+=delta[active,axes]
    return visible
