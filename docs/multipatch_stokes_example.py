# Two-patch example of the multipatch Stokes discretization: build it, query elements, boundary sides and interior
# edges, evaluate across the patch interface, and assemble a global H(div) mass matrix.  The contract it shows is
# docs/multipatch_stokes_handoff.md.  It checks what it shows and exits nonzero if a check fails; ctest runs it as
# python_multipatch_stokes_example_test.
#
#   PYTHONPATH=<sweeps build>/src/api python docs/multipatch_stokes_example.py
import sys

try:
    import numpy as np
except ImportError:
    print("numpy is not available; not run")
    sys.exit(77)

import splines

S0, S1, T0, T1 = splines.PatchSide.S0, splines.PatchSide.S1, splines.PatchSide.T0, splines.PatchSide.T1
problems = []


def check(condition, message):
    if not condition:
        problems.append(message)


# 1. Geometry.  Patch 0 is x in [0, 2], patch 1 is x in [2, 5], both y in [0, 2], degree 2, under the non-affine
# map G( x, y ) = ( x + 0.1 y^2, y + 0.05 x^2 ).  Control points are G at the Greville points, 2 x n with s fastest.
# Glued sides must have the same breaks and degree along the side (up to translation and reversal); the patches'
# own degrees and breaks normal to the side may differ.
degree = 2


def open_knots(n_cells):
    return [0.0] * degree + [float(i) for i in range(n_cells + 1)] + [float(n_cells)] * degree


def greville(knots):
    return [sum(knots[k + 1:k + degree + 1]) / degree for k in range(len(knots) - degree - 1)]


def patch_geometry(n_s, n_t, x_offset):
    knots_s, knots_t = open_knots(n_s), open_knots(n_t)
    xs = [x_offset + x for x in greville(knots_s)]
    ys = greville(knots_t)
    control_points = np.array([[x + 0.1 * y * y for y in ys for x in xs], [y + 0.05 * x * x for y in ys for x in xs]])
    return splines.PatchGeometry(knot_vec_s=splines.KnotVector(knots_s, 1e-10),
                                 knot_vec_t=splines.KnotVector(knots_t, 1e-10),
                                 degree_s=degree, degree_t=degree, control_points=control_points)


patches = [patch_geometry(2, 2, 0.0), patch_geometry(3, 2, 2.0)]
gluing = [(splines.PatchSideRef(patch=0, side=S1), splines.PatchSideRef(patch=1, side=S0))]

# elems_to_refine[l] lists level l leaves by patch-local, level-local ( i, j ); level l + 1 halves every cell.
# Refining patch 0's ( 1, 0 ) and patch 1's ( 0, 1 ) makes the interface coarse-fine one way for y in [0, 1]
# and the other way for y in [1, 2].
elems_to_refine = [[splines.PatchElement(patch=0, i=1, j=0), splines.PatchElement(patch=1, i=0, j=1)]]
nsd = splines.NavierStokesHierarchicalMultiPatchDiscretization(patches, gluing, elems_to_refine)
check(nsd.checkRefinementPolicy(splines.RefinementPolicy.NFormSupport).satisfied, "NFormSupport is not satisfied")

# 2. Elements.  An element is a Face named by its lowest dart; activeLeafElementInfo gives its patch, level and
# patch-local, level-local indices.  Connectivity is in global ids: an H1 function or a normal H(div) function on
# the interface is one id shared by both patches; L2 functions are never shared.
faces = {face.dart: face for face in nsd.elements()}
leaf = {info["dart"]: info for info in nsd.activeLeafElementInfo()}
check(sorted(faces) == sorted(leaf), "elements() and activeLeafElementInfo() name different leaves")
print("leaves per patch:", [sum(info["patch"] == p for info in leaf.values()) for p in range(len(patches))])
print("functions: H1", nsd.H1.numTotalFunctions(), "H(div)", nsd.HDIV.numTotalFunctions(),
      "L2", nsd.L2.numTotalFunctions())

hdiv_by_patch = [set(), set()]
for dart, face in faces.items():
    hdiv_by_patch[leaf[dart]["patch"]].update(nsd.HDIV.connectivity(face))
print("H(div) ids shared by both patches:", sorted(hdiv_by_patch[0] & hdiv_by_patch[1]))

# 3. Boundary, by ( patch, side ).  The names S0, S1, T0, T1 are the patch's parent sides ( s = 0, s = 1, t = 0,
# t = 1 ), not physical directions.  A glued side raises ValueError, a patch past the last IndexError.
boundary_normal_dofs = set()
for ref in nsd.boundaryPatchSides():
    darts = nsd.boundaryElementDarts(ref.patch, ref.side)
    normal_dofs = nsd.boundaryPerpendicularHDivFuncs(ref.patch, ref.side)
    print("patch", ref.patch, ref.side, ":", len(darts), "leaves,", "normal H(div) ids", normal_dofs)
    check(all(leaf[d]["patch"] == ref.patch for d in darts), "a boundary leaf is on another patch")
    boundary_normal_dofs.update(normal_dofs)
print("H(div) ids to constrain for a no-penetration wall everywhere:", len(boundary_normal_dofs))
try:
    nsd.boundaryElementDarts(0, S1)
    check(False, "a glued side did not raise")
except ValueError as e:
    print("glued side:", e)


# 4. Interior edges.  interiorEdgeSegments() lists every interior edge piece once; the patch-interface pieces come
# last and are patchInterfaceEdgeSegments().  For q in [0, 1], start + q ( end - start ) on first and on second is
# one physical point.  On an interface, either normal coordinate may be 0 or 1 and second's tangential coordinate
# may decrease, so take the normal from the geometry, as StokesFlow's InteriorPenalty does.
def sample(face, parent, coefficients):
    nsd.localizeElement(face)
    nsd.localizeParentPoint(np.asarray(parent, dtype=float))
    values = np.asarray(nsd.evaluateSpatialHDivBasisValues())
    return np.asarray(nsd.mapping()).ravel(), np.asarray(nsd.jacobian()), values.T @ coefficients[
        nsd.HDIV.connectivity(face)]


def key(segment):
    return (segment["first"].dart, segment["second"].dart, tuple(segment["first_start"]), tuple(segment["first_end"]),
            tuple(segment["second_start"]), tuple(segment["second_end"]))


segments = nsd.interiorEdgeSegments()
interface = nsd.patchInterfaceEdgeSegments()
check(len(interface) > 0 and [key(s) for s in segments[len(segments) - len(interface):]] == [key(s) for s in interface],
      "the interface segments are not the tail of interiorEdgeSegments()")
print("interior edge segments:", len(segments), "of which on the interface:", len(interface))

coefficients = np.random.default_rng(1).uniform(-1.0, 1.0, nsd.HDIV.numTotalFunctions())
largest_tangential_jump = 0.0
for segment in interface:
    check(leaf[segment["first"].dart]["patch"] != leaf[segment["second"].dart]["patch"],
          "an interface segment joins one patch")
    for q in (0.25, 0.5, 0.75):
        first_parent = np.add(segment["first_start"], q * np.subtract(segment["first_end"], segment["first_start"]))
        second_parent = np.add(segment["second_start"],
                               q * np.subtract(segment["second_end"], segment["second_start"]))
        x, jacobian, u_first = sample(segment["first"], first_parent, coefficients)
        y, _, u_second = sample(segment["second"], second_parent, coefficients)
        tangent = jacobian @ np.subtract(segment["first_end"], segment["first_start"])
        tangent /= np.linalg.norm(tangent)
        normal = np.array([tangent[1], -tangent[0]])
        check(np.linalg.norm(x - y) <= 1e-10, "segment ends are not one point: " + repr(x) + " " + repr(y))
        check(abs((u_first - u_second) @ normal) <= 1e-10, "normal flux jumps across the interface")
        largest_tangential_jump = max(largest_tangential_jump, abs((u_first - u_second) @ tangent))
print("largest tangential jump of a random H(div) field on the interface: %.3g" % largest_tangential_jump)

# 5. Assembly.  A global H(div) mass matrix from element connectivity, 3 x 3 Gauss points on each leaf.
points, weights = np.polynomial.legendre.leggauss(3)
points, weights = (points + 1.0) / 2.0, weights / 2.0
mass = np.zeros((nsd.HDIV.numTotalFunctions(), nsd.HDIV.numTotalFunctions()))
for face in faces.values():
    ids = np.asarray(nsd.HDIV.connectivity(face))
    nsd.localizeElement(face)
    for a, wa in zip(points, weights):
        for b, wb in zip(points, weights):
            nsd.localizeParentPoint(np.array([a, b]))
            values = np.asarray(nsd.evaluateSpatialHDivBasisValues())
            # Signed, as StokesFlow uses it.  Construction samples det > 0; here it is in [0.83, 1] (41 x 41 grid).
            mass[np.ix_(ids, ids)] += wa * wb * nsd.jacobianDeterminant() * values @ values.T
check(np.allclose(mass, mass.T), "the mass matrix is not symmetric")
check(np.all(np.linalg.eigvalsh(mass) > 0.0), "the mass matrix is not positive definite")
print("H(div) mass matrix:", mass.shape, "smallest eigenvalue %.3g" % np.linalg.eigvalsh(mass)[0])

for problem in problems:
    print("PROBLEM:", problem)
sys.exit(1 if problems else 0)
