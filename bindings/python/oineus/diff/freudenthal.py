import numpy as np
import eagerpy as epy

from .. import _oineus
from .._dtype import real_module_for
from .diff_filtration import DiffFiltration
from ._tensor_utils import tensor_to_real_numpy, gather_values


def freudenthal_filtration(data, negate=False, wrap=False, max_dim=3, *, slim=True, n_threads=1):
    tensor = epy.astensor(data)
    np_data = tensor_to_real_numpy(tensor)
    # a float32 tensor builds a genuine float32 filtration (its diagram and the C++
    # optimizer are float32); the autograd values gathered below keep the tensor dtype
    sub = real_module_for(np_data)
    max_dim = min(max_dim, np_data.ndim)
    # slim=True (the default, matching oineus.freudenthal_filtration) builds the compact
    # (anchor,type) FreudenthalFiltration_ND for D=1,2,3,4 on non-wrap grids; wrap grids and
    # D>=5 fall back to the fat universal Filtration. The critical-vertex array cv is a flat
    # index array into the data, identical between the slim and fat paths, so the gathered
    # values are unchanged. Pass slim=False to force the fat encoding.
    if slim and (not wrap) and (1 <= np_data.ndim <= 4):
        grid_cls = {1: sub.Grid_1D, 2: sub.Grid_2D, 3: sub.Grid_3D, 4: sub.Grid_4D}[np_data.ndim]
        grid = grid_cls(np_data, wrap=wrap, values_on="vertices")
        fil, cv = grid.freudenthal_filtration_and_critical_vertices_slim(
            max_dim=max_dim, negate=negate, n_threads=n_threads
        )
    else:
        fil, cv = sub.get_freudenthal_filtration_and_crit_vertices(
            np_data, negate, wrap, max_dim, n_threads
        )
    values = gather_values(tensor, cv)
    return DiffFiltration(fil, values)
