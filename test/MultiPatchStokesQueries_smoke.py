# Binding smoke test for the multipatch Stokes queries: elements, connectivity and the spatial bases through the
# Python path, and one physical point with equal H1 value and H(div) normal flux across a coarse-fine interface;
# the boundary queries by ( patch, side ): record shape, leaf darts and exception translation.  Correctness is
# tested in C++ (HierarchicalMultiPatchAmr_test).
import sys

try:
    import numpy as np
except ImportError:
    print("numpy is not available; not run")
    sys.exit(77)

import splines

problems = []
tol = 1e-10


def check(condition, message):
    if not condition:
        problems.append(message)


def agree(a, b):
    # Mixed: |a - b| <= tol * max( 1, |a|, |b| ).  False for a nonfinite input.
    a, b = np.atleast_1d(a), np.atleast_1d(b)
    return bool(np.linalg.norm(a - b) <= tol * max(1.0, np.linalg.norm(a), np.linalg.norm(b)))


def open_knots(n_cells, degree):
    return [0.0] * degree + [float(i) for i in range(n_cells + 1)] + [float(n_cells)] * degree


def greville(knots, degree):
    return [sum(knots[k + 1:k + degree + 1]) / degree for k in range(len(knots) - degree - 1)]


# Patch 0 spans x in [0, 2], patch 1 x in [2, 5], both y in [0, 2]; patch 0's S1 glued to patch 1's S0.  Control
# points are G( greville ) with G( x, y ) = ( x + 0.1 y^2, y + 0.05 x^2 ), so the shared coefficients agree and the
# map is not affine.  Marks make the interface coarse-fine one way for t in [0, 1] and the other way for t in [1, 2].
degree = 2
patch_cells = [(2, 2), (3, 2)]
x_offsets = [0.0, 2.0]
marks = [[(0, 1, 0), (1, 0, 1)]]


def patch_geometry(p):
    n_s, n_t = patch_cells[p]
    knots_s, knots_t = open_knots(n_s, degree), open_knots(n_t, degree)
    xs = [x_offsets[p] + x for x in greville(knots_s, degree)]
    ys = greville(knots_t, degree)
    cpts = np.array([[x + 0.1 * y * y for y in ys for x in xs], [y + 0.05 * x * x for y in ys for x in xs]])
    return splines.PatchGeometry(knot_vec_s=splines.KnotVector(knots_s, 1e-10),
                                 knot_vec_t=splines.KnotVector(knots_t, 1e-10),
                                 degree_s=degree, degree_t=degree, control_points=cpts)


patches = [patch_geometry(0), patch_geometry(1)]
gluing = [(splines.PatchSideRef(patch=0, side=splines.PatchSide.S1),
           splines.PatchSideRef(patch=1, side=splines.PatchSide.S0))]
elems = [[splines.PatchElement(patch=p, i=i, j=j) for p, i, j in level] for level in marks]
nsd = splines.NavierStokesHierarchicalMultiPatchDiscretization(patches, gluing, elems)

faces = {f.dart: f for f in nsd.elements()}
infos = nsd.activeLeafElementInfo()
check(sorted(faces) == sorted(info["dart"] for info in infos), "elements() darts are not the leaf darts")

rng = np.random.default_rng(1)
h1_coeffs = rng.uniform(-1.0, 1.0, nsd.H1.numTotalFunctions())
hdiv_coeffs = rng.uniform(-1.0, 1.0, nsd.HDIV.numTotalFunctions())


def sample(face, parent):
    nsd.localizeElement(face)
    nsd.localizeParentPoint(np.array(parent))
    h1_basis, hdiv_basis = nsd.H1.evaluateBasis(), nsd.piolaTransformedHDIVBasis()
    h1_conn, hdiv_conn = nsd.H1.connectivity(face), nsd.HDIV.connectivity(face)
    where = "element " + str(face.dart) + " at " + repr(parent)
    check(h1_basis.shape == (len(h1_conn), 1), where + ": H1 basis shape " + repr(h1_basis.shape))
    check(hdiv_basis.shape == (len(hdiv_conn), 2), where + ": H(div) basis shape " + repr(hdiv_basis.shape))
    check(len(hdiv_conn) == nsd.HDIV.numFunctions(face), where + ": H(div) connectivity length")
    check(all(0 <= fid < nsd.HDIV.numTotalFunctions() for fid in hdiv_conn), where + ": H(div) id out of range")
    return {"x": np.asarray(nsd.mapping()).ravel(), "t": np.asarray(nsd.parametricPoint()).ravel()[1],
            "jacobian": np.asarray(nsd.jacobian()), "h1": float(h1_basis[:, 0] @ h1_coeffs[h1_conn]),
            "hdiv": hdiv_basis.T @ hdiv_coeffs[hdiv_conn]}


def t_range(face):
    return sample(face, (0.0, 0.0))["t"], sample(face, (1.0, 1.0))["t"]


def on_side(info, p, last):
    n_s = patch_cells[p][0] * 2**info["level"]
    return info["patch"] == p and info["indices"][0] == (n_s - 1 if last else 0)


firsts = [faces[info["dart"]] for info in infos if on_side(info, 0, True)]
seconds = [faces[info["dart"]] for info in infos if on_side(info, 1, False)]
check(len(firsts) == 3 and len(seconds) == 3, "interface leaves: " + str(len(firsts)) + " and " + str(len(seconds)))

pairs = 0
tangential_jumps = 0
for first in firsts:
    a0, a1 = t_range(first)
    for second in seconds:
        b0, b1 = t_range(second)
        lo, hi = max(a0, b0), min(a1, b1)
        if hi - lo <= tol:
            continue
        pairs += 1
        for q in (0.2, 0.7):
            t = lo + q * (hi - lo)
            u = sample(first, (1.0, (t - a0) / (a1 - a0)))
            w = sample(second, (0.0, (t - b0) / (b1 - b0)))
            where = "elements " + str(first.dart) + " | " + str(second.dart) + " at t = " + str(t)
            check(agree(u["x"], w["x"]), where + ": points " + repr(u["x"]) + " and " + repr(w["x"]))
            check(abs(u["x"][0] - (2.0 + 0.1 * t * t)) <= 0.2, where + ": point " + repr(u["x"]) + " off the interface")
            check(agree(u["h1"], w["h1"]), where + ": H1 values " + repr(u["h1"]) + " and " + repr(w["h1"]))
            tangent = u["jacobian"][:, 1] / np.linalg.norm(u["jacobian"][:, 1])
            normal = np.array([tangent[1], -tangent[0]])
            check(agree(u["hdiv"] @ normal, w["hdiv"] @ normal),
                  where + ": normal fluxes " + repr(u["hdiv"] @ normal) + " and " + repr(w["hdiv"] @ normal))
            tangential_jumps += abs((u["hdiv"] - w["hdiv"]) @ tangent) > 1e-6
check(pairs == 4, str(pairs) + " overlapping interface pairs, not 4")
check(tangential_jumps > 0, "no tangential jump: the flux check cannot tell the two sides apart")


# Boundary queries.  A leaf is on an unglued side when its level index is first or last along the side's axis.
S0, S1, T0, T1 = splines.PatchSide.S0, splines.PatchSide.S1, splines.PatchSide.T0, splines.PatchSide.T1
unglued = [(0, S0), (0, T0), (0, T1), (1, S1), (1, T0), (1, T1)]
refs = nsd.boundaryPatchSides()
check(all(isinstance(r, splines.PatchSideRef) for r in refs), "boundaryPatchSides is not a list of PatchSideRef")
check([(r.patch, r.side) for r in refs] == unglued, "boundaryPatchSides: " + repr([(r.patch, r.side) for r in refs]))


def leaf_on(info, p, side):
    axis = 0 if side in (S0, S1) else 1
    n = patch_cells[p][axis] * 2**info["level"]
    return info["patch"] == p and info["indices"][axis] == (0 if side in (S0, T0) else n - 1)


for p, side in unglued:
    where = "patch " + str(p) + " " + str(side)
    edges = nsd.boundaryEdges(patch=p, side=side)
    darts = nsd.boundaryElementDarts(p, side)
    funcs = nsd.boundaryPerpendicularHDivFuncs(p, side)
    check(isinstance(edges, list) and all(isinstance(e, splines.Edge) for e in edges), where + ": edges")
    check(isinstance(darts, list) and all(isinstance(d, int) for d in darts), where + ": darts")
    check(len(edges) == len(darts), where + ": " + str(len(edges)) + " edges, " + str(len(darts)) + " darts")
    expected = sorted(info["dart"] for info in infos if leaf_on(info, p, side))
    check(len(expected) > 0 and sorted(darts) == expected, where + ": darts " + repr(darts) + ", not " + repr(expected))
    check(isinstance(funcs, list) and len(funcs) > 0 and all(isinstance(f, int) for f in funcs), where + ": functions")
    check(funcs == sorted(set(funcs)) and all(0 <= f < nsd.HDIV.numTotalFunctions() for f in funcs),
          where + ": functions not ascending, distinct ids: " + repr(funcs))


def outcome(call):
    try:
        call()
    except Exception as e:
        return type(e).__name__ + ": " + str(e)
    return "returned"


glued_message = "ValueError: The patch side is glued to another patch, not on the boundary."
refusals = [((0, S1), glued_message), ((1, S0), glued_message),
            ((0, splines.PatchSide(7)), "ValueError: Unknown patch side."),
            ((2, S0), "IndexError: Patch is outside the discretization.")]
for method in ("boundaryEdges", "boundaryElementDarts", "boundaryPerpendicularHDivFuncs"):
    for (p, side), expected in refusals:
        got = outcome(lambda: getattr(nsd, method)(p, side))
        check(got == expected, method + "(" + str(p) + ", " + str(side) + "): " + got + ", not " + expected)


# The orientation sample: both patches reflected in y = 1 keep the interface coefficients equal, so patch 0 is refused
# first; std::invalid_argument arrives as ValueError.
def reflected(g):
    cpts = np.array(g.control_points)
    return splines.PatchGeometry(knot_vec_s=g.knot_vec_s, knot_vec_t=g.knot_vec_t, degree_s=g.degree_s,
                                 degree_t=g.degree_t, control_points=np.array([cpts[0], 2.0 - cpts[1]]))


flipped = [reflected(g) for g in patches]
orientation_calls = [
    ("TP", "", lambda g: splines.NavierStokesTPDiscretization(g.knot_vec_s, g.knot_vec_t, degree, degree,
                                                              g.control_points)),
    ("NURBS TP", "", lambda g: splines.NURBSNavierStokesTPDiscretization(
        g.knot_vec_s, g.knot_vec_t, degree, degree, g.control_points, np.ones(g.control_points.shape[1]))),
    ("multipatch", "Patch 0: ", None)]
for name, prefix, build in orientation_calls:
    call = (lambda: splines.NavierStokesHierarchicalMultiPatchDiscretization(flipped, gluing, [])) if build is None \
        else (lambda: build(flipped[0]))
    got = outcome(call)
    check(got.startswith("ValueError: " + prefix + "det( dx/ds ) = -")
          and got.endswith(" at a sample point of level 0 element ( 0, 0 ); the geometry must preserve orientation."),
          name + " reflected: " + got)
    if build is not None:
        got = outcome(lambda: build(patches[0]))
        check(got == "returned", name + " unreflected: " + got)

for problem in problems:
    print(problem)
print(str(len(problems)) + " problems")
sys.exit(1 if problems else 0)
