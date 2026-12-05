import math
import pickle

import numpy as np
import pytest
import oineus as oin
from oineus._dtype import REAL_DTYPE


def test_combinatorial_simplex_api():
    sigma = oin.CombinatorialSimplex([0, 1])
    sigma_with_id = oin.CombinatorialSimplex(7, [0, 1])

    assert list(iter(sigma)) == [0, 1]
    assert sigma[0] == 0

    sigma.id = 3
    _ = sigma.vertices
    _ = sigma.uid
    _ = sigma.dim
    _ = sigma.boundary()
    _ = sigma.join(new_vertex=2)

    assert sigma == sigma
    _ = (sigma != sigma_with_id)
    _ = hash(sigma)
    _ = repr(sigma)

    sigma_back = pickle.loads(pickle.dumps(sigma))
    assert sigma_back == sigma


def test_combinatorial_prod_simplex_api():
    prod = oin.CombinatorialProdSimplex([0], [1])
    prod.id = 11

    _ = prod.factor_1
    _ = prod.factor_2
    _ = prod.uid
    _ = prod.dim
    _ = prod.boundary()

    assert prod == prod
    _ = hash(prod)
    _ = repr(prod)

    prod_back = pickle.loads(pickle.dumps(prod))
    assert prod_back == prod


def test_simplex_api():
    sigma = oin.Simplex([0, 1], 0.25)
    sigma_with_id = oin.Simplex(5, [0, 1], 0.5)

    assert list(iter(sigma)) == [0, 1]
    assert sigma[1] == 1

    sigma.id = 9
    sigma.sorted_id = 1
    _ = sigma.vertices
    _ = sigma.uid
    _ = sigma.value
    _ = sigma.dim
    _ = sigma.boundary()
    _ = sigma.combinatorial_simplex
    _ = sigma.combinatorial_cell
    _ = sigma.join(new_vertex=2, value=0.75)

    assert sigma == sigma
    _ = (sigma != sigma_with_id)
    _ = hash(sigma)
    _ = repr(sigma)

    sigma_back = pickle.loads(pickle.dumps(sigma))
    assert sigma_back == sigma


def test_prod_simplex_api():
    sigma = oin.Simplex([0], 0.1)
    tau = oin.Simplex([1], 0.2)

    prod = oin.ProdSimplex([0], [1], 0.5)
    prod_alt = oin.ProdSimplex([1], [2], 0.6)

    prod.id = 4
    prod.sorted_id = 2
    _ = prod.factor_1
    _ = prod.factor_2
    _ = prod.cell_1
    _ = prod.cell_2
    _ = prod.uid
    _ = prod.value
    _ = prod.dim
    _ = prod.boundary()
    _ = prod.combinatorial_cell

    assert prod == prod
    _ = (prod != prod_alt)
    _ = hash(prod)
    _ = repr(prod)

    prod_back = pickle.loads(pickle.dumps(prod))
    assert prod_back == prod


def test_griddomain_1d_api():
    dom = oin.GridDomain_1D(2)
    _ = dom.shape
    assert dom == dom
    _ = hash(dom)

    dom_back = pickle.loads(pickle.dumps(dom))
    assert dom_back == dom


def test_griddomain_2d_api():
    dom = oin.GridDomain_2D(2, 3)
    _ = dom.shape
    assert dom == dom
    _ = hash(dom)

    dom_back = pickle.loads(pickle.dumps(dom))
    assert dom_back == dom


def test_griddomain_3d_api():
    dom = oin.GridDomain_3D(2, 2, 2)
    _ = dom.shape
    assert dom == dom
    _ = hash(dom)

    dom_back = pickle.loads(pickle.dumps(dom))
    assert dom_back == dom


def test_grid_1d_api():
    data = np.array([0.0, 1.0], dtype=REAL_DTYPE)
    grid = oin.Grid_1D(data, wrap=False, values_on="vertices")

    _ = grid.data_location
    _ = grid.cube_filtration(max_dim=1, negate=False, n_threads=1)
    _ = grid.cube_filtration_and_critical_indices(max_dim=1, negate=False, n_threads=1)
    _ = grid.freudenthal_filtration(max_dim=1, negate=False, n_threads=1)
    _ = grid.freudenthal_filtration_and_critical_vertices(max_dim=1, negate=False, n_threads=1)


def test_grid_2d_api():
    data = np.zeros((2, 2), dtype=REAL_DTYPE)
    grid = oin.Grid_2D(data, wrap=False, values_on="vertices")

    _ = grid.data_location
    _ = grid.cube_filtration(max_dim=2, negate=False, n_threads=1)
    _ = grid.cube_filtration_and_critical_indices(max_dim=2, negate=False, n_threads=1)
    _ = grid.freudenthal_filtration(max_dim=2, negate=False, n_threads=1)
    _ = grid.freudenthal_filtration_and_critical_vertices(max_dim=2, negate=False, n_threads=1)


def test_grid_3d_api():
    data = np.zeros((2, 2, 2), dtype=REAL_DTYPE)
    grid = oin.Grid_3D(data, wrap=False, values_on="vertices")

    _ = grid.data_location
    _ = grid.cube_filtration(max_dim=3, negate=False, n_threads=1)
    _ = grid.cube_filtration_and_critical_indices(max_dim=3, negate=False, n_threads=1)
    _ = grid.freudenthal_filtration(max_dim=3, negate=False, n_threads=1)
    _ = grid.freudenthal_filtration_and_critical_vertices(max_dim=3, negate=False, n_threads=1)


def test_combinatorial_cube_1d_api():
    dom = oin.GridDomain_1D(2)
    cube = oin.CombinatorialCube_1D(anchor_vertex=[0], spanning_dims=[0], domain=dom)
    cube_alt = oin.CombinatorialCube_1D(dom, 0)

    _ = cube.dim
    _ = cube.uid
    _ = cube.vertices
    _ = cube.anchor_vertex
    cube.id = 12
    _ = cube.domain
    _ = cube.boundary()
    _ = cube.coboundary()
    _ = cube.top_cofaces()
    _ = repr(cube)
    _ = str(cube)

    assert cube == cube
    _ = (cube != cube_alt)
    _ = hash(cube)

    cube_back = pickle.loads(pickle.dumps(cube))
    assert cube_back == cube


def test_combinatorial_cube_2d_api():
    dom = oin.GridDomain_2D(2, 2)
    cube = oin.CombinatorialCube_2D(anchor_vertex=[0, 0], spanning_dims=[0, 1], domain=dom)
    cube_alt = oin.CombinatorialCube_2D(dom, 0)

    _ = cube.dim
    _ = cube.uid
    _ = cube.vertices
    _ = cube.anchor_vertex
    cube.id = 7
    _ = cube.domain
    _ = cube.boundary()
    _ = cube.coboundary()
    _ = cube.top_cofaces()
    _ = repr(cube)
    _ = str(cube)

    assert cube == cube
    _ = (cube != cube_alt)
    _ = hash(cube)

    cube_back = pickle.loads(pickle.dumps(cube))
    assert cube_back == cube


def test_combinatorial_cube_3d_api():
    dom = oin.GridDomain_3D(2, 2, 2)
    cube = oin.CombinatorialCube_3D(anchor_vertex=[0, 0, 0], spanning_dims=[0, 1, 2], domain=dom)
    cube_alt = oin.CombinatorialCube_3D(dom, 0)

    _ = cube.dim
    _ = cube.uid
    _ = cube.vertices
    _ = cube.anchor_vertex
    cube.id = 5
    _ = cube.domain
    _ = cube.boundary()
    _ = cube.coboundary()
    _ = cube.top_cofaces()
    _ = repr(cube)
    _ = str(cube)

    assert cube == cube
    _ = (cube != cube_alt)
    _ = hash(cube)

    cube_back = pickle.loads(pickle.dumps(cube))
    assert cube_back == cube


def test_cube_1d_api():
    dom = oin.GridDomain_1D(2)
    cube = oin.Cube_1D(anchor_vertex=[0], spanning_dims=[0], domain=dom, value=1.0)
    cube_alt = oin.Cube_1D(dom, 0, 0.5)

    _ = cube.dim
    _ = cube.uid
    cube.value = 2.0
    _ = cube.vertices
    _ = cube.boundary()
    _ = cube.coboundary()
    _ = cube.top_cofaces()
    _ = repr(cube)
    _ = str(cube)

    assert cube == cube
    _ = (cube != cube_alt)
    _ = hash(cube)

    _ = pickle.dumps(cube)
    cube_back = pickle.loads(pickle.dumps(cube))
    assert cube_back == cube


def test_cube_2d_api():
    dom = oin.GridDomain_2D(2, 2)
    cube = oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[0, 1], domain=dom, value=1.0)
    cube_alt = oin.Cube_2D(dom, 0, 0.5)

    _ = cube.dim
    _ = cube.uid
    cube.value = 2.5
    _ = cube.vertices
    _ = cube.boundary()
    _ = cube.coboundary()
    _ = cube.top_cofaces()
    _ = repr(cube)
    _ = str(cube)

    assert cube == cube
    _ = (cube != cube_alt)
    _ = hash(cube)

    cube_back = pickle.loads(pickle.dumps(cube))
    assert cube_back == cube


def test_cube_3d_api():
    dom = oin.GridDomain_3D(2, 2, 2)
    cube = oin.Cube_3D(anchor_vertex=[0, 0, 0], spanning_dims=[0, 1, 2], domain=dom, value=1.0)
    cube_alt = oin.Cube_3D(dom, 0, 0.5)

    _ = cube.dim
    _ = cube.uid
    cube.value = 3.0
    _ = cube.vertices
    _ = cube.boundary()
    _ = cube.coboundary()
    _ = cube.top_cofaces()
    _ = repr(cube)
    _ = str(cube)

    assert cube == cube
    _ = (cube != cube_alt)
    _ = hash(cube)

    cube_back = pickle.loads(pickle.dumps(cube))
    assert cube_back == cube


# ---- constructor / indexing validation at the Python trust boundary ----
# Invalid cells used to be accepted silently: negative/duplicate simplex vertices
# collided on the same uid, and a negative cube uid segfaulted Python when the
# filtration wrote it through the dense uid->sorted_id index.

@pytest.mark.parametrize("cls", [oin.Simplex, oin.CombinatorialSimplex])
@pytest.mark.parametrize("bad", [[-1], [0, 0], [1, 1, 2], []])
def test_simplex_constructor_rejects_invalid_vertices(cls, bad):
    with pytest.raises(ValueError):
        cls(bad)


def test_simplex_getitem_bounds_and_negative_index():
    s = oin.Simplex([3, 5, 7])
    assert s[0] == 3
    assert s[-1] == 7
    assert s[-3] == 3
    with pytest.raises(IndexError):
        _ = s[3]
    with pytest.raises(IndexError):
        _ = s[-4]

    cs = oin.CombinatorialSimplex([3, 5, 7])
    assert cs[-1] == 7
    with pytest.raises(IndexError):
        _ = cs[3]


@pytest.mark.parametrize("make_cube", [
    lambda d, x: oin.Cube_1D(d, x, 0.0),
    lambda d, x: oin.CombinatorialCube_1D(d, x),
])
@pytest.mark.parametrize("bad_uid", [-1, 10_000_000])
def test_cube_constructor_rejects_invalid_uid(make_cube, bad_uid):
    dom = oin.GridDomain_1D(4)
    with pytest.raises(ValueError):
        make_cube(dom, bad_uid)


def test_valid_cube_still_builds_filtration():
    d = oin.GridDomain_1D(4)
    c0 = oin.Cube_1D(d, 0, 0.0)
    fil = oin.Filtration([c0])
    assert fil.size() == 1


def test_cube_anchor_spanning_constructor_validation():
    dom = oin.GridDomain_2D(3, 3)
    # valid anchor + spanning dims still works
    ok = oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[0, 1], domain=dom, value=1.0)
    assert ok.dim == 2
    # anchor outside the domain
    with pytest.raises(ValueError):
        oin.Cube_2D(anchor_vertex=[3, 0], spanning_dims=[0], domain=dom, value=0.0)
    # spanning dimension outside [0, ambient dim)
    with pytest.raises(ValueError):
        oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[2], domain=dom, value=0.0)
    # duplicate spanning dimension
    with pytest.raises(ValueError):
        oin.Cube_2D(anchor_vertex=[0, 0], spanning_dims=[0, 0], domain=dom, value=0.0)


def test_prod_simplex_constructor_validation():
    # product cells validate both vertex lists at the same trust boundary
    with pytest.raises(ValueError):
        oin.CombinatorialProdSimplex([0, 0], [1])
    with pytest.raises(ValueError):
        oin.CombinatorialProdSimplex([0], [-1])
    with pytest.raises(ValueError):
        oin.ProdSimplex([0, 0], [1], 0.0)
    with pytest.raises(ValueError):
        oin.ProdSimplex([0], [-1], 0.0)


def test_grid_repr_is_bounded_and_deterministic():
    # grids had no repr (default <object at 0x...>); the wired operator<< also
    # carried a latent domain_ typo that only surfaced once it was instantiated.
    g = oin.Grid_2D(np.zeros((3, 4)), wrap=False, values_on="vertices")
    r = repr(g)
    assert r.startswith("Grid(")
    assert "data_location=vertices" in r
    # deterministic: no raw pointer address in the repr
    assert repr(g) == repr(oin.Grid_2D(np.zeros((3, 4))))


def test_simplex_join_validation():
    # join() adds a vertex outside the validating constructors, so it must apply
    # the same checks -- else join(-1) or join(existing) mis-encodes the uid.
    s = oin.Simplex([0, 1], 0.0)
    with pytest.raises(ValueError):
        s.join(-1, 0.0)
    with pytest.raises(ValueError):
        s.join(0, 0.0)                       # already present -> duplicate
    assert list(s.join(2, 0.5).vertices) == [0, 1, 2]

    cs = oin.CombinatorialSimplex([0, 1])
    with pytest.raises(ValueError):
        cs.join(-1)
    with pytest.raises(ValueError):
        cs.join(1)


@pytest.mark.parametrize("cls", [oin.Simplex, oin.CombinatorialSimplex])
def test_simplex_dimension_limit(cls):
    # the uid packs n_vertices+1 into 4 bits -> at most 14 vertices (dim 13);
    # range(14) and range(30) would otherwise collide on the same uid.
    _ = cls(list(range(14)))                 # dim 13, ok
    with pytest.raises(ValueError):
        cls(list(range(15)))                 # dim 14, would collide


@pytest.mark.parametrize("cls", [oin.Simplex, oin.CombinatorialSimplex])
def test_simplex_rank_limit(cls):
    # the rank sum_i C(v_i, i + 1) of the sorted vertices must stay below 2^124, where the
    # size tag starts; beyond it the uid would alias another simplex
    a = 2 ** 60
    assert cls([a, 2 * a]).uid == (3 << 124) | 2 ** 121   # rank a + C(2a, 2) = 2^121 fits
    with pytest.raises(ValueError):
        cls([3 * a, 6 * a])                  # rank 2^124 + 2^121
    with pytest.raises(ValueError):
        cls([a, a + 1, a + 2])
    # a 4-simplex fits on vertex ids up to about 7.6e7
    vs = list(range(7 * 10**7 - 5, 7 * 10**7))
    assert cls(vs).uid == (6 << 124) | sum(math.comb(v, i + 1) for i, v in enumerate(vs))
    with pytest.raises(ValueError):
        cls(list(range(8 * 10**7 - 5, 8 * 10**7)))
    join = (lambda s, v: s.join(v, 0.0)) if cls is oin.Simplex else (lambda s, v: s.join(v))
    with pytest.raises(ValueError):
        join(cls([a, 2 * a]), 6 * a)


def test_duplicate_cells_are_rejected():
    # two cells with one uid: the second used to overwrite the first in the uid index and
    # leave a spurious essential H1 bar
    cells = [oin.Simplex([0], 0.0), oin.Simplex([1], 0.0), oin.Simplex([0, 1], 1.0),
             oin.Simplex([0, 1], 2.0)]
    with pytest.raises(RuntimeError, match="same uid"):
        oin.Filtration(cells)
    d = oin.GridDomain_1D(4)
    with pytest.raises(RuntimeError, match="same uid"):
        oin.Filtration([oin.Cube_1D(d, 0, 0.0), oin.Cube_1D(d, 0, 1.0)])
    # unpickling rebuilds the uid index, so it checks the cells too
    fil = oin.Filtration(cells[:3])
    state = list(fil.__getstate__())
    state[1] = list(state[1]) + [oin.Simplex([0, 1], 2.0)]
    with pytest.raises(RuntimeError, match="same uid"):
        type(fil).__new__(type(fil)).__setstate__(tuple(state))
    # so does unpickling a slim filtration (it stores its cells fat)
    cf = oin.cube_filtration(np.array([1.0, 2.0, 0.5]))
    state = list(cf.__getstate__())
    state[1] = list(state[1]) + [state[1][0]]
    with pytest.raises(RuntimeError, match="same uid"):
        type(cf).__new__(type(cf)).__setstate__(tuple(state))


def test_cube_opposite_corner_validation():
    d = oin.GridDomain_1D(4)                  # vertices 0..3
    # an edge (spans dim 0) anchored at the last vertex has its far corner at
    # vertex 4, outside the domain -> malformed boundary
    with pytest.raises(ValueError):
        oin.Cube_1D(anchor_vertex=[3], spanning_dims=[0], domain=d, value=0.0)
    with pytest.raises(ValueError):
        oin.CombinatorialCube_1D(d, (3 << 4) | 1)   # same cube via uid
    # anchored one step in, it fits
    _ = oin.Cube_1D(anchor_vertex=[2], spanning_dims=[0], domain=d, value=0.0)
