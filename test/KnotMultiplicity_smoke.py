# new_knot_multiplicity (master 2c4860b, merged into piola_dev): range check, exact counts under full refinement,
# H1 - H(div) + L2 = 1, NFormSupport, the level 0 orientation check, and geometry unchanged by refinement.
import sys

try:
    import numpy as np
except ImportError:
    print("numpy is not available; not run")
    sys.exit(77)

import splines

problems = []
RANGE_MESSAGE = "New knot multiplicity must be between 1 and the parent degree."
N_S, N_T = 3, 2
CLASSES = (splines.NavierStokesHierarchicalDiscretization, splines.AdaptiveLocalNavierStokesHierarchicalDiscretization)


def check(condition, message):
    if not condition:
        problems.append(message)


def open_knots(n_cells, degree):
    return [0.0] * degree + [float(i) for i in range(n_cells + 1)] + [float(n_cells)] * degree


def greville(knots, degree):
    return [sum(knots[k + 1:k + degree + 1]) / degree for k in range(len(knots) - degree - 1)]


def build(p_s, p_t, marks, cls=splines.NavierStokesHierarchicalDiscretization, fold=False, **kwargs):
    ks, kt = open_knots(N_S, p_s), open_knots(N_T, p_t)
    gs, gt = greville(ks, p_s), greville(kt, p_t)
    # Non-affine, orientation preserving on [0, 3] x [0, 2].
    cpts = np.array([[x + 0.1 * y * y for y in gt for x in gs], [y + 0.05 * x * x for y in gt for x in gs]])
    if fold:  # GeometryOrientation_test's corner fold: identity with ( s 4, t 0 ) moved to ( 0, 0 ).
        cpts = np.array([[x for y in gt for x in gs], [y for y in gt for x in gs]])
        cpts[:, 4] = 0.0
    return cls(knot_vec_s=splines.KnotVector(ks, 1e-10), knot_vec_t=splines.KnotVector(kt, 1e-10), degree_s=p_s,
               degree_t=p_t, control_points=cpts, elems_to_refine=marks, **kwargs)


def raised(call):
    try:
        call()
    except Exception as e:
        return e
    return None


def counts(nsd):
    return nsd.H1.numTotalFunctions(), nsd.HDIV.numTotalFunctions(), nsd.L2.numTotalFunctions()


ALL_LEVEL_0 = [[(i, j) for j in range(N_T) for i in range(N_S)]]
PARTIAL = [[(1, 0), (2, 1)], [(2, 0)]]
DEGREES = ((2, 2), (3, 3), (3, 2))

# 1. Range: 0 and min( p_s, p_t ) + 1 are refused, with or without marks, by both bound classes.
for p_s, p_t in DEGREES:
    for m in (0, min(p_s, p_t) + 1):
        for cls in CLASSES:
            for marks in ([], PARTIAL):
                e = raised(lambda: build(p_s, p_t, marks, cls, new_knot_multiplicity=m))
                check(isinstance(e, ValueError) and str(e) == RANGE_MESSAGE,
                      "%s p=(%d,%d) m=%d marks=%s: %r" % (cls.__name__, p_s, p_t, m, marks, e))

for p_s, p_t in DEGREES:
    for m in range(1, min(p_s, p_t) + 1):
        tag = "p=(%d,%d) m=%d" % (p_s, p_t, m)
        # 2. Every level 0 cell marked: the active space is level 1's tensor product space, where each of the N
        # new knots has multiplicity m.  Per direction H1 has p + 1 + ( N - 1 ) + N m functions and L2 one fewer.
        h1_s, h1_t = (p + 1 + (n - 1) + n * m for p, n in ((p_s, N_S), (p_t, N_T)))
        expected = (h1_s * h1_t, h1_s * (h1_t - 1) + (h1_s - 1) * h1_t, (h1_s - 1) * (h1_t - 1))
        for cls in CLASSES:
            full = build(p_s, p_t, ALL_LEVEL_0, cls, new_knot_multiplicity=m)
            got = counts(full)
            check(got == expected, "%s %s full refinement: counts %s, expected %s" % (cls.__name__, tag, got, expected))
            check(full.checkRefinementPolicy(splines.RefinementPolicy.NFormSupport).satisfied,
                  "%s %s full refinement fails NFormSupport" % (cls.__name__, tag))

        # 3. Partial marks over two levels: H1 - H(div) + L2 = 1.  NFormSupport is checked; these raw marks fail
        # it at every m, m = 1 included, so only its running is asserted.
        nsd = build(p_s, p_t, PARTIAL, new_knot_multiplicity=m)
        h1, hdiv, l2 = counts(nsd)
        check(h1 - hdiv + l2 == 1, "%s partial: H1 - H(div) + L2 = %d - %d + %d" % (tag, h1, hdiv, l2))
        policy = raised(lambda: print("%s partial: counts %s, NFormSupport satisfied %s" % (
            tag, (h1, hdiv, l2), nsd.checkRefinementPolicy(splines.RefinementPolicy.NFormSupport).satisfied)))
        check(policy is None, "%s: checkRefinementPolicy raised %r" % (tag, policy))

        # 4. Refinement does not move the geometry: at the same knot-space point, the refined and the unrefined
        # discretizations map to the same x.
        coarse = build(p_s, p_t, [], new_knot_multiplicity=m)
        by_dart = {face.dart: face for face in coarse.elements()}
        coarse_faces = {tuple(info["indices"]): by_dart[info["dart"]] for info in coarse.activeLeafElementInfo()}
        largest = 0.0
        for face in nsd.elements():
            nsd.localizeElement(face)
            for a in (0.2, 0.5, 0.8):
                for b in (0.2, 0.5, 0.8):
                    nsd.localizeParentPoint(np.array([a, b]))
                    s, t = np.asarray(nsd.parametricPoint()).ravel()
                    x = np.asarray(nsd.mapping()).ravel()
                    i, j = min(int(s), N_S - 1), min(int(t), N_T - 1)
                    coarse.localizeElement(coarse_faces[(i, j)])
                    coarse.localizeParentPoint(np.array([s - i, t - j]))
                    check(np.allclose(np.asarray(coarse.parametricPoint()).ravel(), [s, t], rtol=0, atol=1e-14),
                          "%s: level 0 element ( %d, %d ) parent frame is not ( s - i, t - j )" % (tag, i, j))
                    largest = max(largest, float(np.max(np.abs(x - np.asarray(coarse.mapping()).ravel()))))
        check(largest <= 1e-12, "%s: refinement moved the geometry by %.3g" % (tag, largest))
        print("%s: largest geometry change under refinement %.3g" % (tag, largest))

# 5. The default is 1.
for cls in CLASSES:
    check(counts(build(2, 2, PARTIAL, cls)) == counts(build(2, 2, PARTIAL, cls, new_knot_multiplicity=1)),
          cls.__name__ + ": the default is not multiplicity 1")

# 6. The orientation check samples level 0, so the multiplicity does not change it.
for cls in CLASSES:
    for m in (1, 2):
        e = raised(lambda: build(2, 2, [[(2, 0)]], cls, fold=True, new_knot_multiplicity=m))
        check(isinstance(e, ValueError) and str(e) == "det( dx/ds ) = -1.08333 at a sample point of level 0 element "
              "( 2, 0 ); the geometry must preserve orientation.", "%s m=%d fold: %r" % (cls.__name__, m, e))

for problem in problems:
    print("PROBLEM:", problem)
print(len(problems), "problems")
sys.exit(1 if problems else 0)
