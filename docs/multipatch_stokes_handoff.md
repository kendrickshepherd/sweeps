# Multipatch Stokes: what Sweeps provides, and what StokesFlow still needs

Status as of 2026-12-08.  Sweeps provides everything below.

- **Sweeps:** branch `piola_dev` of github.com/kendrickshepherd/sweeps.  Work there; `master` stays as it
  is until this stabilizes.  `piola_dev` includes `new_knot_multiplicity` (2c4860b, from `master`) on the
  single-patch polynomial hierarchical classes.
- **StokesFlow** (8314151) takes the Sweeps build from `SWEEPS_API_PATH=<sweeps build>/src/api` and
  requires NFormSupport on each new single-patch hierarchy.  It has no multipatch changes yet.
- **To start:** build Sweeps, run `docs/multipatch_stokes_example.py`, then `pytest tests` in StokesFlow.

This note gives:

- the contract;
- a working example, `docs/multipatch_stokes_example.py`, which ctest runs as
  `python_multipatch_stokes_example_test`;
- the StokesFlow work that remains;
- the questions that need an answer before closure and grading can go multipatch.

The queries are tested in C++ (Catch2) and in Python smoke tests.  `outstanding_issues.txt`, STEP 10.8,
increments 1 to 5, records which test covers what and how each was checked.

Scope: 2d only.  Each patch is refined hierarchically, and patches are coupled strongly across
conforming interfaces.  Nonconforming interfaces are not supported.

## 1. Building a discretization

```python
nsd = splines.NavierStokesHierarchicalMultiPatchDiscretization(patches, gluing, elems_to_refine)
```

- **`patches`**: a list of `splines.PatchGeometry(knot_vec_s=, knot_vec_t=, degree_s=, degree_t=,
  control_points=)`.  `control_points` is 2 x n, with s varying fastest.
- **`gluing`**: a list of `(PatchSideRef(patch=, side=), PatchSideRef(patch=, side=))` pairs.  The
  side names fix the orientation.  A side named twice raises ValueError ("Gluing names a patch side
  more than once.").
- **Matching sides.**  Two glued sides must have the same breaks and the same degree along the side,
  up to translation, permutation and reversal.  Otherwise construction raises ValueError ("Strong
  multipatch coupling requires matching tangential spline parameterizations ...").  A scaled
  interface also raises: breaks [0, 1, 2] against [0, 2, 4], for example.  Degree and breaks normal
  to the side may differ between the two patches.
- **Shared control points.**  Shared H1 control points must agree to 1e-10, mixed:
  |a - b| <= 1e-10 max(1, |a|, |b|).  Otherwise construction raises ValueError ("Patch geometries
  disagree on a shared H1 coefficient.").
- **Orientation.**  Each patch must preserve orientation.  Construction samples det(dx/ds) at
  (degree + 1)^2 interior points of every level 0 element.  Unless every sample is positive and
  finite, it raises ValueError, for example "Patch 1: det( dx/ds ) = -1.5 at a sample point of
  level 0 element ( 0, 0 ); the geometry must preserve orientation.".  This runs after the shared
  control point check.  A sample can refute positivity but cannot prove it: a fold that lies
  between the samples passes.  The single-patch classes, NURBS included, now run the same check
  without the "Patch N: " prefix.  For them this is a contract change: a reflected geometry used
  to construct.  A geometry with 3 rows of control points is not checked.
- **`elems_to_refine`**: `elems_to_refine[l]` lists level-l leaves as `PatchElement(patch=, i=, j=)`.
  (i, j) are patch-local and level-local.  Level l + 1 halves every level-l cell, on every patch.
  - A mark whose patch or (i, j) is out of range raises IndexError.
  - A mark that is not a leaf, or a repeated mark, raises RuntimeError.
  - A tuple in place of a `PatchElement` raises TypeError.
- **Knot multiplicity.**  The multipatch class has no `new_knot_multiplicity`.  Each level inserts its
  midpoint knots once, as `new_knot_multiplicity=1` does on one patch.
- **Policy.**  `checkRefinementPolicy(RefinementPolicy.NFormSupport)` and
  `requireRefinementPolicy(...)` work as on one patch, and `PolicyFailure` has `patch`.

## 2. Elements, coordinates, numbering

- **Elements.**  `elements()` returns `Face`s, and each leaf is named by the lowest global dart of its
  face.  `activeLeafElementInfo()` gives `dart`, `patch`, `level` and `indices` for every leaf, with
  the same darts as `elements()`.  The indices are patch-local and level-local.
- **Evaluators.**  Parent coordinates are [0, 1]^2 in the patch's own (s, t) frame.  Every basis
  method that StokesFlow's `Required/` code calls exists on the multipatch class, except three (see
  below).  That includes `localizePoint`, `mapping`, `jacobian`, `jacobianDeterminant`,
  `parentToSpatialJacobian`, `piolaTransformedHDIVBasis` and its first and second derivatives.  On a
  refined two-patch probe:
  - `localizePoint` and `localizeParentPoint` give the same `mapping()`;
  - `piolaTransformedHDIVBasis()` equals `evaluateSpatialHDivBasisValues()`.
- **`parametricPoint()` is patch-local, and each patch's coordinates start at 0 whatever its
  knots.**  A patch with s knots 5..8 reports s in [0, 3], for example.  Two patches can report the
  same parametric point at different physical points.  On a multipatch discretization, any code that
  turns parametric coordinates into a position must use `mapping()` or work per patch.  That covers:
  - the `transform_to_unit_square_first` paths;
  - `span_index` on element centres;
  - `knot_spans` counts.
- **Missing methods.**  The class has no `knotVectors()`, `hierarchicalRefinementDiagnostics()` or
  `l2LevelSupports(level)`.  For a patch's level-0 knots, use its `PatchGeometry.knot_vec_s` and
  `knot_vec_t`.  `control_points` is 2 x (global H1 count).
- **Global ids.**  `H1.connectivity(face)`, `HDIV.connectivity(face)` and `L2.connectivity(face)`
  give global ids.
  - An H1 function is one id shared by both patches.  So is an H(div) function with a normal
    component on an interface.  The normal component of H(div) is therefore continuous across an
    interface, and the tangential component is not.
  - L2 functions are never shared.
  - The example has 36 H1 functions, 62 H(div) and 27 L2.

## 3. Boundary, by (patch, side)

S0, S1, T0 and T1 are the patch's parent sides: s = 0, s = 1, t = 0 and t = 1.  They are not
physical directions.  On one patch they are the parent-frame left, right, bottom and top, which is
how `find_boundary_elements` already pairs them.

| Call | Returns |
| --- | --- |
| `boundaryPatchSides()` | the `PatchSideRef`s glued to no other patch, by patch, then S0, S1, T0, T1 |
| `boundaryEdges(patch, side)` | the leaf `Edge`s on that side; no order is promised |
| `boundaryElementDarts(patch, side)` | the lowest dart of each edge's leaf, in the same order as the edges |
| `boundaryPerpendicularHDivFuncs(patch, side)` | the global H(div) ids whose normal component is nonzero somewhere on that side, ascending |

The three per-side calls raise these errors:

- IndexError for a patch past the last ("Patch is outside the discretization.");
- ValueError for a glued side ("The patch side is glued to another patch, not on the boundary.");
- ValueError for a side that is not one of the four ("Unknown patch side.").

`boundaryPerpendicularHDivFuncs` uses the same criterion as the evaluation loop in
`find_boundary_elements`: the normal trace is nonzero somewhere on the side.  Sweeps computes it from
the basis structure.  Tests check it against evaluated normal fluxes on every boundary side of 4
two-patch layouts (side by side, stacked, half turn, quarter turn), at degrees 2 and 3.

**Single-patch change** (both tensor-product and hierarchical):

- `boundaryPerpendicularHDivFuncs(side)` now raises ValueError for an unknown side.  Before, it fell
  off a switch, which is undefined behaviour.
- The hierarchical result is now ascending and distinct.  Before, 13 to 78 ids were repeated after
  the distinct ones.

In StokesFlow, the only user is `find_normal_parallel_boundary_conditions` (`Required/CommonFuncs.py`
line 277), and it has no callers.

## 4. Interior edges

`interiorEdgeSegments()` lists each interior edge piece once.  Each piece is a dict:

- `first` and `second` are `Face`s;
- `first_start`, `first_end`, `second_start` and `second_end` are parent points.

For q in [0, 1], `start + q (end - start)` on `first` and the same on `second` is one physical point.

- **Within one patch.**  These segments come first.  In each, `first` is the lower element along the
  edge normal and sits at normal coordinate 1; `second` sits at 0.  At a coarse-fine edge, the
  tangential coordinates cover only part of [0, 1].
- **Across a patch interface.**  These segments come last, and this tail is
  `patchInterfaceEdgeSegments()`.  Each joins one leaf on each patch, over the part of the interface
  they share.  Either element's normal coordinate may be 0 or 1.  On a reversed interface, second's
  tangential coordinate decreases.  So take the normal from the geometry, not from the record.

StokesFlow's two users already take the normal from the geometry.  This is argued from the code; it
has not been run on a multipatch discretization.

- **`InteriorPenalty.LocalStiffnessMatrix_InteriorPenalty_RT`** builds the tangent as
  `parentToSpatialJacobian() @ (first_end - first_start)`, then flips the normal so it points away
  from `first`'s centre.  It reads nothing else from the record.
- **`ResidualBasedEstimator.add_traction_jump_residuals`** gets its segments from `interior_edges`,
  so interface segments are included.  It uses one normal for both sides and integrates the squared
  jump, so the sign of the normal does not matter.

## 5. Refinement queries

On a multipatch discretization:

- `activeLeafElementInfo()`, with `patch`;
- `h1PatchLevelActiveIds(patch, level)` and `l2PatchLevelActiveIds(patch, level)`;
- `l2PatchLevelSupports(patch, level)`: a dict from id to a list of (i, j) cells, the same shape as
  the single-patch `l2LevelSupports(level)`;
- `checkRefinementPolicy` and `requireRefinementPolicy`.

The id-valued queries return ids in that patch's level space, not global ids.  So a (patch, id) pair
names a function uniquely, and an id alone does not.  A patch or level out of range raises
IndexError.

## 6. StokesFlow work list

Line numbers are from StokesFlow commit 8314151.  Paths are relative to StokesFlow.

1. **Input.**
   - Build the discretization from a list of `PatchGeometry`s and a gluing.  This happens in
     `Problem_Setup.py`, where the discretizations are constructed (lines 429–433, 516–519 and
     910–913), and in the input files.
   - `Problem_Setup.py` line 351 counts cells from `rb.knotVectors()`.  Lines 467 and 773 pass one
     patch's knot vectors to closure.
   - Boundary conditions need a map from each `PatchSideRef` in `boundaryPatchSides()` to a physical
     condition, such as a wall or an inflow.  This map replaces the four names left, right, bottom
     and top.
2. **Boundary data.**
   - **Where.**  `find_boundary_elements` (`Required/CommonFuncs.py` line 315) feeds everything
     else:
     - `_boundary_element_sets` (line 25) and `_lr_to_boundary_dofs` (`Required/BoundaryConditions.py`
       line 33);
     - the solvers, through those two: `Solver_StokesFlow.py` lines 52–55, 77 and 207;
       `Solver_NonlinearNavierStokes.py` lines 44–46, 56, 217–218 and 534–559;
       `Solver_L2Projection.py` and `Solver_check.py`, lines 40–42 of each;
     - the face loops in `BoundaryConditions.py` (from line 195) and `Nitsche_tan.py`;
     - the boundary upwinding in `LocalAssembly.py` (lines 87–185 and 187–293).
   - **Calls.**  Called the single-patch way, `boundaryElementDarts(side)` raises TypeError on a
     multipatch discretization.  Instead, loop over `boundaryPatchSides()` and call
     `boundaryElementDarts(patch, side)`.  `boundaryPerpendicularHDivFuncs(patch, side)` can replace
     the evaluation loop.
   - **Keys.**  Darts are global, and a leaf's parent side lies on its own patch's side.  So the face
     loops keep working if each parent-side name maps to the union, over patches, of the darts on
     that unglued side.  This is argued from the code, not run.  What does not carry over is reading
     a name as a physical side: `skip_faces`, the outflow face, and each side's boundary data need
     (patch, side) keys.
   - **Fallback.**  Always pass `boundary_sets`.  The bounding-box fallback in `_is_boundary_face`
     (line 45) is wrong on a multipatch domain.
   - **Normal sign.**  The face loops get the outward normal by rotating the parent tangent by side
     name.  That is outward only where the patch's Jacobian determinant is positive.  Construction
     now refuses a patch whose determinant is not positive at a sample (§1), so a reflected patch
     cannot reach the face loops.  A fold between samples still can.  The quadrature
     (`gq_bc.GetFaceQuadraturePoints`) is per parent side and needs no change.
3. **Coordinates.**  Use `mapping()` wherever `parametricPoint()` stands in for a position (§2):
   - `BoundaryConditions.py` line 229;
   - `Nitsche_tan.py` line 90;
   - `LocalAssembly.py` lines 37, 560 and 629;
   - `Convergence.py` lines 196, 265, 287, 358, 372 and 390;
   - `ResidualBasedEstimator.py` lines 204 and 216.
4. **Degree and DOF counts.**
   - `is_hierarchical(basis)` is True for a multipatch discretization, because `knotVectors` is
     missing.
   - `GetSplineDegree` returns [].  `GetNumberH1FirstComponent` returns (H(div) count, 0).
   - Check that the hierarchical branches need nothing that depends on a single patch.
5. **Interior penalty.**  `interior_edges` prefers `interiorEdgeSegments()` and falls back to
   `knotVectors()` only when that method is missing.  Test the assembly of §4 on an interface with a
   manufactured solution.
6. **Estimator.**  The element terms carry over once item 3 is done.  The traction-jump term already
   takes interface segments (§4).  Whether its weight should differ on an interface is question 5 in
   §7.
7. **Navier–Stokes.**  `Solver_NonlinearNavierStokes.py` uses the same paths as Stokes: boundary data
   (item 2) and interior edges (lines 169, 305 and 448).
8. **Marking, closure, grading.**  The only closure called is `close_multilevel_residual_cells`
   (`Required/RefinementUtilities.py` line 427, called from `Problem_Setup.py` lines 467 and 773).
   `close_residual_marked_cells` has no callers.
   - **Keys.**  Cells are keyed (level, row, col), and cells are counted from one patch's
     `knot_spans`, at lines 542 and 724.  Multipatch needs (patch, level, i, j), which
     `activeLeafElementInfo` gives with `patch`.  Pass refinements as `PatchElement`s.
   - **Acceptance.**  A transition is accepted when some active L2 functions are removed at level ℓ
     and some are added at ℓ + 1.  The code reads that from `hierarchicalRefinementDiagnostics()`
     through `_active_ids_at_level` (line 406).  The support neighbourhood reads
     `l2LevelSupports(level)` (line 556).  Per patch, `l2PatchLevelActiveIds` and
     `l2PatchLevelSupports` give the same data as (patch, id) pairs.  The Euler characteristic is
     printed with the label "not used for acceptance".
   - **Grading.**  `share_edge` (line 731) decides adjacency from knot-space bounds, so it cannot see
     across an interface.
   - See §7.
9. **VTK.**  `export_vtk.py` (lines 608 and 644) reads `knotVectors()`.  Sample each leaf through
   `elements()` and `mapping()` instead.
10. **Tests.**  `docs/multipatch_stokes_example.py` is a starting template.  It builds two patches
    with a coarse-fine interface, loops over boundary sides, samples across the interface and
    assembles a global matrix.  A multipatch Stokes test could start from its geometry, with the
    manufactured solution evaluated through `mapping()`.

## 7. Questions before closure and grading go multipatch

These are questions, not code.

1. **Is per-patch L2 activity the intended acceptance?**  From the code, closure accepts a transition
   on L2 active ids and uses L2 supports; nothing else (§6, item 8).  Sweeps provides both per patch.
   A multipatch acceptance would be the same test on (patch, id) pairs.  Is that what you intend?  Or
   do you want a multipatch `hierarchicalRefinementDiagnostics()` anyway, for example for the
   printed H(div) and Euler diagnostics?
2. **Euler characteristic.**  The printed check expects H1 - H(div) + L2 = 1.  On a multipatch
   domain the right value is 1 minus the number of holes, so it has to come from the domain.  The
   example has no hole, and there 36 - 62 + 27 = 1.
3. **Supports across interfaces.**  L2 supports never cross a patch interface, so a support
   neighbourhood stops at one.  Is that what you want?  Or should the neighbourhood follow the
   H(div) normal functions, which do cross?
4. **Neighbours for grading.**  `interiorEdgeSegments()` covers every edge-adjacent pair, including
   pairs across an interface.  Will StokesFlow take edge neighbours from it?  Or should Sweeps
   provide cross-interface neighbour queries?  Corner neighbours across patches cannot come from the
   segments, and they matter where three or more patches meet (ledger D1).
5. **Estimator at interfaces.**  On a patch interface the normal velocity is continuous, and the
   tangential velocity and the traction are not.  Does the traction-jump term there need a
   different weight or h than on an interior edge?  In particular, what about coarse-fine interface
   pieces?
