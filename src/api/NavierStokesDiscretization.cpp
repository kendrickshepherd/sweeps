#include <NavierStokesDiscretization.hpp>
#include <KnotVector.hpp>

#include <IndexOperations.hpp>
#include <HierarchicalTPSplineSpace.hpp>
#include <MultiPatchSplineFactory.hpp>
#include <TraceExtraction.hpp>
#include <TraceMesh.hpp>
#include <HierarchicalMultiPatchCombinatorialMap.hpp>
#include <CombinatorialMapMethods.hpp>
#include <ParentDomain.hpp>
#include <ParentPoint.hpp>
#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>
#include <string>

namespace api
{
    namespace
    {
        void checkGeometryColumnCount( const basis::SplineSpace& ss, const Eigen::MatrixXd& cpts )
        {
            if( cpts.cols() != static_cast<Eigen::Index>( ss.numFunctions() ) )
                throw std::runtime_error( "Geometry control point count does not match the H1 spline space." );
        }

        Eigen::MatrixXd homogeneousControlPoints( const Eigen::MatrixXd& control_points,
                                                  const Eigen::VectorXd& weights )
        {
            if( control_points.cols() != weights.size() )
                throw std::runtime_error( "NURBS control point and weight counts must match." );
            if( control_points.rows() == 0 )
                throw std::runtime_error( "NURBS control points must have at least one spatial coordinate." );

            Eigen::MatrixXd homogeneous( control_points.rows() + 1, control_points.cols() );
            for( Eigen::Index i = 0; i < control_points.cols(); i++ )
            {
                const double weight = weights( i );
                if( weight <= 0.0 or not std::isfinite( weight ) )
                    throw std::runtime_error( "NURBS weights must be positive and finite." );
                homogeneous.col( i ).head( control_points.rows() ) = weight * control_points.col( i );
                homogeneous( control_points.rows(), i ) = weight;
            }

            return homogeneous;
        }

        Eigen::VectorXd weightsFromHomogeneousControlPoints( const Eigen::MatrixXd& homogeneous_cpts )
        {
            if( homogeneous_cpts.rows() < 2 )
                throw std::runtime_error( "Homogeneous NURBS control points must have at least two rows." );

            const Eigen::VectorXd weights = homogeneous_cpts.bottomRows( 1 ).transpose();
            for( Eigen::Index i = 0; i < weights.size(); i++ )
                if( weights( i ) <= 0.0 or not std::isfinite( weights( i ) ) )
                    throw std::runtime_error( "Homogeneous NURBS weights must be positive and finite." );

            return weights;
        }

        Eigen::MatrixXd dehomogenizedControlPoints( const Eigen::MatrixXd& homogeneous_cpts )
        {
            const Eigen::VectorXd weights = weightsFromHomogeneousControlPoints( homogeneous_cpts );
            Eigen::MatrixXd control_points( homogeneous_cpts.rows() - 1, homogeneous_cpts.cols() );
            for( Eigen::Index i = 0; i < homogeneous_cpts.cols(); i++ )
                control_points.col( i ) = homogeneous_cpts.col( i ).head( homogeneous_cpts.rows() - 1 ) / weights( i );

            return control_points;
        }

        // The orientation sample of NavierStokesDiscretization, on a 2d level 0 space.
        void requireOrientationPreserving( const basis::TPSplineSpace& level0,
                                           eval::SplineSpaceEvaluator&& geometry,
                                           const Eigen::MatrixXd& geometry_cpts,
                                           const size_t degree_s,
                                           const size_t degree_t,
                                           const std::string& prefix = "" )
        {
            const auto points = []( const size_t degree ) {
                std::vector<double> out;
                for( size_t k = 0; k <= degree; k++ ) out.push_back( ( k + 0.5 ) / ( degree + 1 ) );
                return out;
            };
            const std::vector<double> s_points = points( degree_s );
            const std::vector<double> t_points = points( degree_t );
            const topology::TPCombinatorialMap& cmap = level0.basisComplex().parametricAtlas().cmap();

            cmap.iterateCellsWhile( 2, [&]( const topology::Cell& elem ) {
                geometry.localizeElement( elem );
                for( const double s : s_points )
                    for( const double t : t_points )
                    {
                        geometry.localizeParentPoint(
                            param::ParentPoint( param::cubeDomain( 2 ), Eigen::Vector2d( s, t ), { false, false, false, false } ) );
                        const Eigen::MatrixXd jacobian = geometry.evaluateParentToSpatialJacobian( geometry_cpts );
                        if( jacobian.rows() != jacobian.cols() ) return false;
                        const double det = jacobian.determinant();
                        if( det > 0.0 and std::isfinite( det ) ) continue;

                        const auto [s_dart, t_dart, pos] = cmap.unflatten( elem.dart() );
                        std::ostringstream message;
                        message << prefix << "det( dx/ds ) = " << det << " at a sample point of level 0 element ( "
                                << s_dart.id() << ", " << t_dart.id() << " ); the geometry must preserve orientation.";
                        throw std::invalid_argument( message.str() );
                    }
                return true;
            } );
        }
    }

    basis::VectorConformingTPSplineSpace buildHDIV( const basis::TPSplineSpace& H1 )
    {
        const auto HDIV_bc = std::make_shared<basis::VectorConformingBasisComplex>( H1.basisComplexPtr() );
        return basis::VectorConformingTPSplineSpace( HDIV_bc, H1 );
    }

    basis::TPSplineSpace buildL2( const std::shared_ptr<const param::TPParametricAtlas>& param,
                                  const basis::VectorConformingTPSplineSpace& HDIV )
    {
        const auto L2_bc =
            std::make_shared<basis::TPBasisComplex>( param,
                                                     HDIV.reducedDegree1dBases().at( 0 )->basisComplexPtr(),
                                                     HDIV.reducedDegree1dBases().at( 1 )->basisComplexPtr() );
        return basis::TPSplineSpace( L2_bc, HDIV.reducedDegree1dBases().at( 0 ), HDIV.reducedDegree1dBases().at( 1 ) );
    }

    NavierStokesTPDiscretization::NavierStokesTPDiscretization( const basis::KnotVector& kv_s,
                                                                const basis::KnotVector& kv_t,
                                                                const size_t degree_s,
                                                                const size_t degree_t,
                                                                const Eigen::MatrixXd& cpts )
        : NavierStokesTPDiscretization( DeferOrientationCheck{}, kv_s, kv_t, degree_s, degree_t, cpts )
    {
        requireOrientationPreserving( H1_ss, eval::SplineSpaceEvaluator( H1_ss, 1 ), cpts, degree_s, degree_t );
    }

    NavierStokesTPDiscretization::NavierStokesTPDiscretization( DeferOrientationCheck,
                                                                const basis::KnotVector& kv_s,
                                                                const basis::KnotVector& kv_t,
                                                                const size_t degree_s,
                                                                const size_t degree_t,
                                                                const Eigen::MatrixXd& cpts )
        : H1_ss( basis::buildBSpline( { kv_s, kv_t }, { degree_s, degree_t } ) ),
          HDIV_ss( buildHDIV( H1_ss ) ),
          L2_ss( buildL2( H1_ss.basisComplex().parametricAtlasPtr(), HDIV_ss ) ),
          cmap_bdry( H1_ss.basisComplex().parametricAtlas().cmap(), { topology::Dart( 0 ) } ),
          cpts( cpts ),
          H1( H1_ss, 3 ),
          HDIV( HDIV_ss, 2 ),
          L2( L2_ss, 1 )
    {
        checkGeometryColumnCount( H1_ss, cpts );
    }

    NURBSNavierStokesTPDiscretization::NURBSNavierStokesTPDiscretization( const basis::KnotVector& kv_s,
                                                                          const basis::KnotVector& kv_t,
                                                                          const size_t degree_s,
                                                                          const size_t degree_t,
                                                                          const Eigen::MatrixXd& control_points,
                                                                          const Eigen::VectorXd& weights )
        : NURBSNavierStokesTPDiscretization(
              kv_s, kv_t, degree_s, degree_t, homogeneousControlPoints( control_points, weights ) )
    {}

    NURBSNavierStokesTPDiscretization::NURBSNavierStokesTPDiscretization( const basis::KnotVector& kv_s,
                                                                          const basis::KnotVector& kv_t,
                                                                          const size_t degree_s,
                                                                          const size_t degree_t,
                                                                          const Eigen::MatrixXd& homogeneous_cpts )
        : NavierStokesTPDiscretization( DeferOrientationCheck{}, kv_s, kv_t, degree_s, degree_t, homogeneous_cpts ),
          euclidean_cpts( dehomogenizedControlPoints( homogeneous_cpts ) ),
          cpt_weights( weightsFromHomogeneousControlPoints( homogeneous_cpts ) ),
          Geometry( H1_ss, 3 )
    {
        requireOrientationPreserving(
            H1_ss, eval::NURBSSpaceEvaluator( H1_ss, 1 ), homogeneous_cpts, degree_s, degree_t );
    }

    std::vector<std::vector<topology::Cell>>
        leafElements( const std::vector<std::shared_ptr<const topology::TPCombinatorialMap>>& refinement_levels,
                      const std::vector<std::vector<std::pair<size_t, size_t>>>& elem_indices_to_refine )
    {
        const size_t dim = refinement_levels.front()->dim();

        std::vector<std::vector<topology::Cell>> out( refinement_levels.size(), std::vector<topology::Cell>() );

        // Start by adding all the first level elements to the output
        iterateCellsWhile( *refinement_levels.at( 0 ), refinement_levels.at( 0 )->dim(), [&]( const topology::Cell& c ) {
            out.front().push_back( c );
            return true;
        } );

        if( elem_indices_to_refine.size() == 0 ) return out;

        // Helper for iterating children
        const topology::HierarchicalTPCombinatorialMap temp_cmap( refinement_levels, out );

        // Convert the input indices to elements
        const auto elem_of_indices = [&refinement_levels,&dim]( const size_t level_ii, const std::pair<size_t, size_t>& iv ) {
            const SmallVector<topology::Dart, 3> unflat_darts( { topology::Dart( iv.first ), topology::Dart( iv.second ) } );
            return topology::Cell( flattenFull( *refinement_levels.at( level_ii ), topology::FullyUnflattenedDart( unflat_darts ) ), dim );
        };

        // Make changes according to the refinement for each level
        for( size_t level_ii = 0; level_ii < elem_indices_to_refine.size(); level_ii++ )
        {
            auto& level_out = out.at( level_ii );
            const auto& level_refine = elem_indices_to_refine.at( level_ii );
            for( const std::pair<size_t, size_t>& elem_indices : level_refine )
            {
                const topology::Cell elem = elem_of_indices( level_ii, elem_indices );
                const auto it = std::remove( level_out.begin(), level_out.end(), elem );
                if( it == level_out.end() ) throw std::runtime_error( "Asked to refine an element that isn't active" );
                level_out.erase( it, level_out.end() );
                temp_cmap.iterateChildren( elem, level_ii, [&]( const topology::Cell& child_elem ) {
                    out.at( level_ii + 1 ).push_back( child_elem );
                    return true;
                } );
            }
        }

        return out;
    }

    basis::HierarchicalTPSplineSpace buildHierarchicalH1(
        const basis::KnotVector& kv_s,
        const basis::KnotVector& kv_t,
        const size_t degree_s,
        const size_t degree_t,
        const std::vector<std::vector<std::pair<size_t, size_t>>>& elems_to_refine,
        const size_t new_knot_multiplicity )
    {
        if( new_knot_multiplicity == 0 || new_knot_multiplicity > std::min( degree_s, degree_t ) )
            throw std::invalid_argument( "New knot multiplicity must be between 1 and the parent degree." );

        const auto refine_knots = [new_knot_multiplicity]( const basis::KnotVector& kv ) {
            if( new_knot_multiplicity == 1 ) return basis::dyadicRefine( kv );
            const auto& knots = kv.uniqueKnotMultiplicities();
            std::vector<std::pair<double, size_t>> refined{ knots.front() };
            for( size_t j = 1; j < knots.size(); ++j )
            {
                refined.push_back( { 0.5 * ( knots[j - 1].first + knots[j].first ), new_knot_multiplicity } );
                refined.push_back( knots[j] );
            }
            return basis::KnotVector( refined );
        };
        std::vector<std::shared_ptr<const basis::TPSplineSpace>> refinement_levels;
        refinement_levels.reserve( elems_to_refine.size() + 1 );

        SmallVector<basis::KnotVector, 3> kvs( { kv_s, kv_t } );
        const SmallVector<size_t, 3> degrees( { degree_s, degree_t } );
        refinement_levels.push_back( std::make_shared<const basis::TPSplineSpace>(
            basis::buildBSpline( kvs, degrees ) ) );

        for( size_t i = 0; i < elems_to_refine.size(); i++ )
        {
            kvs.at( 0 ) = refine_knots( kvs.at( 0 ) );
            kvs.at( 1 ) = refine_knots( kvs.at( 1 ) );
            refinement_levels.push_back( std::make_shared<const basis::TPSplineSpace>(
                basis::buildBSpline( kvs, degrees ) ) );
        }

        std::vector<std::shared_ptr<const topology::TPCombinatorialMap>> refinement_level_cmaps;
        refinement_level_cmaps.reserve( refinement_levels.size() );
        std::transform( refinement_levels.begin(),
                        refinement_levels.end(),
                        std::back_inserter( refinement_level_cmaps ),
                        []( const auto& ss ) { return ss->basisComplex().parametricAtlas().cmapPtr(); } );

        return basis::buildHierarchicalSplineSpace( refinement_levels, leafElements( refinement_level_cmaps, elems_to_refine ) );
    }

    basis::VectorConformingHierarchicalTPSplineSpace buildHDIV( const basis::HierarchicalTPSplineSpace& H1 )
    {
        const auto HDIV_bc = std::make_shared<basis::VectorConformingBasisComplex>( H1.basisComplexPtr() );
        return basis::VectorConformingHierarchicalTPSplineSpace( HDIV_bc, H1 );
    }

    basis::HierarchicalTPSplineSpace buildL2( const std::shared_ptr<const param::HierarchicalTPParametricAtlas>& param,
                                              const basis::VectorConformingHierarchicalTPSplineSpace& HDIV )
    {
        std::vector<std::shared_ptr<const basis::TPBasisComplex>> refinement_level_bcs;
        std::vector<std::shared_ptr<const basis::TPSplineSpace>> refinement_level_ss;
        refinement_level_bcs.reserve( param->cmap().numLevels() );
        refinement_level_ss.reserve( param->cmap().numLevels() );

        const auto& param_levels = param->refinementLevels();

        const auto& scalar_basis_levels_s = HDIV.scalarBases().at( 0 )->refinementLevels();
        const auto& scalar_basis_levels_t = HDIV.scalarBases().at( 1 )->refinementLevels();

        for( size_t i = 0; i < param->cmap().numLevels(); i++ )
        {
            const auto& source_ss = std::dynamic_pointer_cast<const basis::BSplineSpace1d>( scalar_basis_levels_t.at( i )->sourcePtr() );
            const auto& line_ss = scalar_basis_levels_s.at( i )->linePtr();
            if( source_ss.get() == nullptr ) throw std::runtime_error( "Bad cast to 1d bspline in creating L2 basis" );

            refinement_level_bcs.push_back( std::make_shared<const basis::TPBasisComplex>(
                param_levels.at( i ), source_ss->basisComplexPtr(), line_ss->basisComplexPtr() ) );

            refinement_level_ss.push_back( std::make_shared<const basis::TPSplineSpace>( refinement_level_bcs.back(), source_ss, line_ss ) );
        }

        const auto L2_bc = std::make_shared<basis::HierarchicalTPBasisComplex>( param, refinement_level_bcs );
        return basis::HierarchicalTPSplineSpace( L2_bc, refinement_level_ss );
    }

    NavierStokesHierarchicalDiscretization::NavierStokesHierarchicalDiscretization(
        const basis::KnotVector& kv_s,
        const basis::KnotVector& kv_t,
        const size_t degree_s,
        const size_t degree_t,
        const Eigen::MatrixXd& unrefined_cpts,
        const std::vector<std::vector<std::pair<size_t, size_t>>>& elems_to_refine,
        const size_t new_knot_multiplicity )
        : NavierStokesHierarchicalDiscretization( DeferOrientationCheck{},
                                                  kv_s,
                                                  kv_t,
                                                  degree_s,
                                                  degree_t,
                                                  unrefined_cpts,
                                                  elems_to_refine,
                                                  new_knot_multiplicity )
    {
        const basis::TPSplineSpace& level0 = *H1_ss.refinementLevels().front();
        requireOrientationPreserving(
            level0, eval::SplineSpaceEvaluator( level0, 1 ), unrefined_cpts, degree_s, degree_t );
    }

    NavierStokesHierarchicalDiscretization::NavierStokesHierarchicalDiscretization(
        DeferOrientationCheck,
        const basis::KnotVector& kv_s,
        const basis::KnotVector& kv_t,
        const size_t degree_s,
        const size_t degree_t,
        const Eigen::MatrixXd& unrefined_cpts,
        const std::vector<std::vector<std::pair<size_t, size_t>>>& elems_to_refine,
        const size_t new_knot_multiplicity )
        : H1_ss( buildHierarchicalH1( kv_s, kv_t, degree_s, degree_t, elems_to_refine, new_knot_multiplicity ) ),
          HDIV_ss( buildHDIV( H1_ss ) ),
          L2_ss( buildL2( H1_ss.basisComplex().parametricAtlasPtr(), HDIV_ss ) ),
          cmap_bdry( H1_ss.basisComplex().parametricAtlas().cmap() ),
          cpts( unrefined_cpts * prolongationOperator( H1_ss ).transpose() ),
          H1( H1_ss, 3 ),
          HDIV( HDIV_ss, 2 ),
          L2( L2_ss, 1 )
    {
        checkGeometryColumnCount( H1_ss, cpts );
    }

    NURBSNavierStokesHierarchicalDiscretization::NURBSNavierStokesHierarchicalDiscretization(
        const basis::KnotVector& kv_s,
        const basis::KnotVector& kv_t,
        const size_t degree_s,
        const size_t degree_t,
        const Eigen::MatrixXd& control_points,
        const Eigen::VectorXd& weights,
        const std::vector<std::vector<std::pair<size_t, size_t>>>& elems_to_refine )
        : NURBSNavierStokesHierarchicalDiscretization(
              kv_s, kv_t, degree_s, degree_t, homogeneousControlPoints( control_points, weights ), elems_to_refine )
    {}

    NURBSNavierStokesHierarchicalDiscretization::NURBSNavierStokesHierarchicalDiscretization(
        const basis::KnotVector& kv_s,
        const basis::KnotVector& kv_t,
        const size_t degree_s,
        const size_t degree_t,
        const Eigen::MatrixXd& homogeneous_cpts,
        const std::vector<std::vector<std::pair<size_t, size_t>>>& elems_to_refine )
        : NavierStokesHierarchicalDiscretization(
              DeferOrientationCheck{}, kv_s, kv_t, degree_s, degree_t, homogeneous_cpts, elems_to_refine, 1 ),
          euclidean_cpts( dehomogenizedControlPoints( homogeneous_cpts ) ),
          cpt_weights( weightsFromHomogeneousControlPoints( homogeneous_cpts ) ),
          Geometry( H1_ss, 3 )
    {
        const basis::TPSplineSpace& level0 = *H1_ss.refinementLevels().front();
        requireOrientationPreserving(
            level0, eval::NURBSSpaceEvaluator( level0, 1 ), homogeneous_cpts, degree_s, degree_t );
    }

    std::vector<topology::Edge> patchSideEdges( const topology::TPCombinatorialMap& cmap, const PatchSide side )
    {
        using TPDartPos = topology::TPCombinatorialMap::TPDartPos;
        if( cmap.dim() != 2 ) throw std::invalid_argument( "patchSideEdges supports only 2d tensor-product maps." );
        const TPDartPos pos = [&] {
            switch( side )
            {
                case PatchSide::S0: return TPDartPos::DartPos3;
                case PatchSide::S1: return TPDartPos::DartPos1;
                case PatchSide::T0: return TPDartPos::DartPos0;
                case PatchSide::T1: return TPDartPos::DartPos2;
            }
            throw std::invalid_argument( "Unknown patch side." );
        }();

        // An s side fixes a source dart and runs along the line map; a t side fixes a line dart.
        const bool s_side = side == PatchSide::S0 or side == PatchSide::S1;
        const topology::CombinatorialMap& fixed_map = s_side ? cmap.sourceCMap() : cmap.lineCMap();
        const topology::CombinatorialMap& along_map = s_side ? cmap.lineCMap() : cmap.sourceCMap();
        const topology::Dart fixed( side == PatchSide::S1 or side == PatchSide::T1 ? fixed_map.maxDartId() : 0 );

        std::vector<topology::Edge> out;
        out.reserve( topology::cellCount( along_map, 1 ) );
        topology::iterateDartsWhile( along_map, [&]( const topology::Dart& along ) {
            out.push_back( s_side ? cmap.flatten( fixed, along, pos ) : cmap.flatten( along, fixed, pos ) );
            return true;
        } );
        return out;
    }

    std::vector<topology::Edge> patchSideEdges( const topology::HierarchicalTPCombinatorialMap& cmap,
                                                const PatchSide side )
    {
        std::vector<topology::Edge> out;
        for( const topology::Edge& base_edge : patchSideEdges( *cmap.refinementLevels().front(), side ) )
            cmap.iterateLeafDescendants( cmap.dartRanges().toGlobalDart( 0, base_edge.dart() ),
                                         [&]( const topology::Dart& leaf_d ) {
                                             out.push_back( topology::Edge( leaf_d ) );
                                             return true;
                                         } );
        return out;
    }

    namespace
    {
        std::vector<topology::Dart::IndexType> elementDarts( const topology::CombinatorialMap& cmap,
                                                             const std::vector<topology::Edge>& edges )
        {
            std::vector<topology::Dart::IndexType> out;
            out.reserve( edges.size() );
            for( const topology::Edge& edge : edges )
                out.push_back( topology::lowestDartId( cmap, topology::Face( edge.dart() ) ) );
            return out;
        }
    } // namespace

    std::vector<topology::Dart::IndexType> patchSideElementDarts( const topology::TPCombinatorialMap& cmap,
                                                                  const PatchSide side )
    {
        return elementDarts( cmap, patchSideEdges( cmap, side ) );
    }

    std::vector<topology::Dart::IndexType> patchSideElementDarts( const topology::HierarchicalTPCombinatorialMap& cmap,
                                                                  const PatchSide side )
    {
        return elementDarts( cmap, patchSideEdges( cmap, side ) );
    }

    namespace
    {
        using InternalConnectionsMap = topology::MultiPatchCombinatorialMap::InternalConnectionsMap;

        size_t sideId( const PatchSide side )
        {
            switch( side )
            {
                case PatchSide::S0: return basis::ElementSide( 0, true ).sideId();
                case PatchSide::S1: return basis::ElementSide( 0, false ).sideId();
                case PatchSide::T0: return basis::ElementSide( 1, true ).sideId();
                case PatchSide::T1: return basis::ElementSide( 1, false ).sideId();
            }
            throw std::invalid_argument( "Unknown patch side." );
        }

        InternalConnectionsMap internalConnections( const size_t n_patches,
                                                    const std::vector<std::pair<PatchSideRef, PatchSideRef>>& gluing )
        {
            using ConstituentSide = topology::MultiPatchCombinatorialMap::ConstituentSide;
            const auto constituent_side = [&]( const PatchSideRef& ref ) {
                if( ref.patch >= n_patches ) throw std::out_of_range( "Gluing names a patch outside the discretization." );
                return ConstituentSide{ ref.patch, sideId( ref.side ) };
            };

            InternalConnectionsMap out;
            for( const auto& [a, b] : gluing )
            {
                const ConstituentSide first = constituent_side( a );
                const ConstituentSide second = constituent_side( b );
                const auto flip = topology::MultiPatchCombinatorialMap::TPPermutation::Flip1d;
                if( not out.emplace( first, std::pair{ flip, second } ).second or
                    not out.emplace( second, std::pair{ flip, first } ).second )
                    throw std::invalid_argument( "Gluing names a patch side more than once." );
            }
            return out;
        }

        void checkPatchGeometries( const std::vector<PatchGeometry>& patches )
        {
            if( patches.empty() ) throw std::invalid_argument( "A multipatch discretization needs at least one patch." );
            const Eigen::Index rows = patches.front().control_points.rows();
            if( rows == 0 ) throw std::invalid_argument( "Control points must have at least one spatial coordinate." );
            for( const PatchGeometry& patch : patches )
            {
                if( patch.control_points.rows() != rows )
                    throw std::invalid_argument( "All patches must have the same spatial dimension." );
                if( not patch.control_points.allFinite() )
                    throw std::invalid_argument( "Control points must be finite." );
            }
        }

        std::vector<std::shared_ptr<const basis::MultiPatchSplineSpace>>
            dyadicH1Levels( const std::vector<PatchGeometry>& patches,
                            const InternalConnectionsMap& connections,
                            const size_t n_levels )
        {
            std::vector<SmallVector<basis::KnotVector, 3>> kvs;
            for( const PatchGeometry& patch : patches ) kvs.push_back( { patch.kv_s, patch.kv_t } );

            std::vector<std::shared_ptr<const basis::MultiPatchSplineSpace>> levels;
            levels.reserve( n_levels );
            for( size_t level = 0; level < n_levels; level++ )
            {
                if( level > 0 )
                    for( SmallVector<basis::KnotVector, 3>& patch_kvs : kvs )
                        for( basis::KnotVector& kv : patch_kvs ) kv = basis::dyadicRefine( kv );

                std::vector<std::shared_ptr<const basis::TPSplineSpace>> level_patches;
                for( size_t patch = 0; patch < patches.size(); patch++ )
                    level_patches.push_back( std::make_shared<const basis::TPSplineSpace>( basis::buildBSpline(
                        kvs.at( patch ), { patches.at( patch ).degree_s, patches.at( patch ).degree_t } ) ) );

                levels.push_back( std::make_shared<const basis::MultiPatchSplineSpace>(
                    basis::buildH1MultiPatchSplineSpace( level_patches, connections ) ) );
            }
            return levels;
        }

        const topology::MultiPatchCombinatorialMap& levelCMap( const basis::MultiPatchSplineSpace& ss )
        {
            return ss.basisComplex().parametricAtlas().cmap();
        }

        std::vector<std::vector<topology::Cell>>
            multiPatchLeafElements( const std::vector<std::shared_ptr<const basis::MultiPatchSplineSpace>>& levels,
                                    const std::vector<std::vector<PatchElement>>& elems_to_refine )
        {
            const size_t n_patches = levelCMap( *levels.front() ).constituents().size();
            std::vector<std::vector<std::vector<std::pair<size_t, size_t>>>> patch_refine(
                n_patches, std::vector<std::vector<std::pair<size_t, size_t>>>( elems_to_refine.size() ) );

            for( size_t level = 0; level < elems_to_refine.size(); level++ )
                for( const auto& [patch, i, j] : elems_to_refine.at( level ) )
                {
                    if( patch >= n_patches )
                        throw std::out_of_range( "A refinement names a patch outside the discretization." );
                    const auto lines =
                        topology::tensorProductComponentCMaps( *levelCMap( *levels.at( level ) ).constituents().at( patch ) );
                    if( i >= topology::cellCount( *lines.at( 0 ), 1 ) or j >= topology::cellCount( *lines.at( 1 ), 1 ) )
                        throw std::out_of_range( "A refinement names an element outside its patch level." );
                    patch_refine.at( patch ).at( level ).emplace_back( i, j );
                }

            std::vector<std::vector<topology::Cell>> out( levels.size() );
            for( size_t patch = 0; patch < n_patches; patch++ )
            {
                std::vector<std::shared_ptr<const topology::TPCombinatorialMap>> patch_levels;
                for( const auto& level : levels ) patch_levels.push_back( levelCMap( *level ).constituents().at( patch ) );

                const std::vector<std::vector<topology::Cell>> patch_leaves =
                    leafElements( patch_levels, patch_refine.at( patch ) );
                for( size_t level = 0; level < levels.size(); level++ )
                    for( const topology::Cell& c : patch_leaves.at( level ) )
                        out.at( level ).emplace_back( levelCMap( *levels.at( level ) ).toGlobalDart( patch, c.dart() ),
                                                      c.dim() );
            }
            return out;
        }

        basis::HierarchicalMultiPatchSplineSpace
            buildHierarchicalMultiPatchH1( const std::vector<PatchGeometry>& patches,
                                           const std::vector<std::pair<PatchSideRef, PatchSideRef>>& gluing,
                                           const std::vector<std::vector<PatchElement>>& elems_to_refine )
        {
            checkPatchGeometries( patches );
            const auto levels =
                dyadicH1Levels( patches, internalConnections( patches.size(), gluing ), elems_to_refine.size() + 1 );
            return basis::buildHierarchicalSplineSpace( levels, multiPatchLeafElements( levels, elems_to_refine ) );
        }

        // Each patch's coefficients prolonged onto its constituent; shared H1 functions must agree.
        Eigen::MatrixXd multiPatchGeometry( const basis::HierarchicalMultiPatchSplineSpace& h1,
                                            const std::vector<PatchGeometry>& patches )
        {
            constexpr double tol = NavierStokesHierarchicalMultiPatchDiscretization::shared_coefficient_tolerance;
            const Eigen::Index rows = patches.front().control_points.rows();
            Eigen::MatrixXd out( rows, h1.numFunctions() );
            std::vector<bool> assigned( h1.numFunctions(), false );

            for( size_t patch = 0; patch < patches.size(); patch++ )
            {
                const basis::HierarchicalTPSplineSpace& constituent = *h1.constituents().at( patch );
                const Eigen::MatrixXd& unrefined = patches.at( patch ).control_points;
                if( unrefined.cols() != static_cast<Eigen::Index>( constituent.refinementLevels().front()->numFunctions() ) )
                    throw std::invalid_argument( "Patch control point count does not match the patch spline space." );

                const Eigen::MatrixXd patch_cpts = unrefined * prolongationOperator( constituent ).transpose();
                const std::vector<basis::FunctionId>& fids = h1.functionIdMap().at( patch );
                if( static_cast<Eigen::Index>( fids.size() ) != patch_cpts.cols() )
                    throw std::logic_error( "Constituent and multipatch H1 function counts differ." );

                for( Eigen::Index j = 0; j < patch_cpts.cols(); j++ )
                {
                    const size_t g = fids.at( j ).id();
                    if( not assigned.at( g ) )
                    {
                        out.col( g ) = patch_cpts.col( j );
                        assigned.at( g ) = true;
                        continue;
                    }
                    for( Eigen::Index r = 0; r < rows; r++ )
                    {
                        const double a = out( r, g );
                        const double b = patch_cpts( r, j );
                        if( not( std::abs( a - b ) <= tol * std::max( { 1.0, std::abs( a ), std::abs( b ) } ) ) )
                            throw std::invalid_argument( "Patch geometries disagree on a shared H1 coefficient." );
                    }
                }
            }

            if( std::find( assigned.begin(), assigned.end(), false ) != assigned.end() )
                throw std::logic_error( "An H1 function has no patch coefficient." );
            return out;
        }
    }

    NavierStokesHierarchicalMultiPatchDiscretization::NavierStokesHierarchicalMultiPatchDiscretization(
        const std::vector<PatchGeometry>& patches,
        const std::vector<std::pair<PatchSideRef, PatchSideRef>>& gluing,
        const std::vector<std::vector<PatchElement>>& elems_to_refine )
        : H1_ss( buildHierarchicalMultiPatchH1( patches, gluing, elems_to_refine ) ),
          HDIV_ss( basis::buildHDivHierarchicalMultiPatchSplineSpace( H1_ss ) ),
          L2_ss( basis::buildL2HierarchicalMultiPatchSplineSpace( HDIV_ss ) ),
          cmap_bdry( H1_ss.basisComplex().parametricAtlas().cmap() ),
          cpts( multiPatchGeometry( H1_ss, patches ) ),
          H1( H1_ss, 3 ),
          HDIV( HDIV_ss, 2 ),
          L2( L2_ss, 1 )
    {
        checkGeometryColumnCount( H1_ss, cpts );
        for( size_t patch = 0; patch < patches.size(); patch++ )
        {
            const basis::TPSplineSpace& level0 = *H1_ss.constituents().at( patch )->refinementLevels().front();
            const PatchGeometry& g = patches.at( patch );
            requireOrientationPreserving( level0,
                                          eval::SplineSpaceEvaluator( level0, 1 ),
                                          g.control_points,
                                          g.degree_s,
                                          g.degree_t,
                                          "Patch " + std::to_string( patch ) + ": " );
        }
    }

    namespace
    {
        // Pairs elements of one patch by their parametric boxes; parametric coordinates are patch-local.
        std::vector<EdgeSegment> samePatchEdgeSegments( const param::ParametricAtlas& atlas,
                                                        const std::vector<topology::Face>& elements,
                                                        const std::vector<size_t>& patches )
        {
            std::vector<EdgeSegment> segments;
            constexpr double tol = 1e-12;
            for( size_t i = 0; i < elements.size(); i++ )
            {
                const Eigen::Vector2d first_start = atlas.parametricStarts( elements.at( i ) ).head<2>();
                const Eigen::Vector2d first_length = atlas.parametricLengths( elements.at( i ) ).head<2>();
                const Eigen::Vector2d first_stop = first_start + first_length;

                for( size_t j = i + 1; j < elements.size(); j++ )
                {
                    if( patches.at( i ) != patches.at( j ) ) continue;
                    const Eigen::Vector2d second_start = atlas.parametricStarts( elements.at( j ) ).head<2>();
                    const Eigen::Vector2d second_length = atlas.parametricLengths( elements.at( j ) ).head<2>();
                    const Eigen::Vector2d second_stop = second_start + second_length;

                    for( size_t normal_axis = 0; normal_axis < 2; normal_axis++ )
                    {
                        const size_t tangent_axis = 1 - normal_axis;
                        const bool first_is_lower =
                            std::abs( first_stop( normal_axis ) - second_start( normal_axis ) ) < tol;
                        const bool second_is_lower =
                            std::abs( second_stop( normal_axis ) - first_start( normal_axis ) ) < tol;
                        if( not first_is_lower and not second_is_lower ) continue;

                        const double overlap_start =
                            std::max( first_start( tangent_axis ), second_start( tangent_axis ) );
                        const double overlap_stop = std::min( first_stop( tangent_axis ), second_stop( tangent_axis ) );
                        if( overlap_stop - overlap_start <= tol ) continue;

                        const topology::Face& lower = first_is_lower ? elements.at( i ) : elements.at( j );
                        const topology::Face& upper = first_is_lower ? elements.at( j ) : elements.at( i );
                        const Eigen::Vector2d& lower_start = first_is_lower ? first_start : second_start;
                        const Eigen::Vector2d& lower_length = first_is_lower ? first_length : second_length;
                        const Eigen::Vector2d& upper_start = first_is_lower ? second_start : first_start;
                        const Eigen::Vector2d& upper_length = first_is_lower ? second_length : first_length;

                        EdgeSegment segment{ lower,
                                             upper,
                                             Eigen::Vector2d::Zero(),
                                             Eigen::Vector2d::Zero(),
                                             Eigen::Vector2d::Zero(),
                                             Eigen::Vector2d::Zero() };
                        segment.first_start( normal_axis ) = segment.first_end( normal_axis ) = 1.0;
                        segment.first_start( tangent_axis ) =
                            ( overlap_start - lower_start( tangent_axis ) ) / lower_length( tangent_axis );
                        segment.first_end( tangent_axis ) =
                            ( overlap_stop - lower_start( tangent_axis ) ) / lower_length( tangent_axis );
                        segment.second_start( tangent_axis ) =
                            ( overlap_start - upper_start( tangent_axis ) ) / upper_length( tangent_axis );
                        segment.second_end( tangent_axis ) =
                            ( overlap_stop - upper_start( tangent_axis ) ) / upper_length( tangent_axis );
                        segments.push_back( segment );
                    }
                }
            }
            return segments;
        }

        // Fragment coordinate xi in the leaf's parent coordinates.
        Eigen::Vector2d fragmentParentPoint( const basis::TraceMeshSide& side, const double xi )
        {
            Eigen::Vector2d out;
            out( side.side.axis ) = side.side.lower ? 0.0 : 1.0;
            out( topology::tangentialAxes( 2, side.side.sideId() ).at( 0 ) ) =
                basis::embedTraceFragmentPoint( side.embedding, Eigen::VectorXd::Constant( 1, xi ) )( 0 );
            return out;
        }
    } // namespace

    std::vector<EdgeSegment> interiorEdgeSegments( const NavierStokesDiscretization& nsd )
    {
        const param::ParametricAtlas& atlas = nsd.getH1().splineSpace().basisComplex().parametricAtlas();
        const auto* multipatch = dynamic_cast<const NavierStokesHierarchicalMultiPatchDiscretization*>( &nsd );

        std::vector<topology::Face> elements;
        std::vector<size_t> patches;
        if( multipatch == nullptr )
            iterateCellsWhile( atlas.cmap(), 2, [&]( const topology::Face& f ) {
                elements.push_back( f );
                patches.push_back( 0 );
                return true;
            } );
        else
            for( const topology::MultiPatchLeafElementInfo& info :
                 topology::leafElementInfos( multipatch->H1_ss.basisComplex().parametricAtlas().cmap() ) )
            {
                elements.emplace_back( info.leaf );
                patches.push_back( info.patch );
            }

        std::vector<EdgeSegment> segments = samePatchEdgeSegments( atlas, elements, patches );
        if( multipatch != nullptr )
        {
            const std::vector<EdgeSegment> interface = patchInterfaceEdgeSegments( *multipatch );
            segments.insert( segments.end(), interface.begin(), interface.end() );
        }
        return segments;
    }

    std::vector<EdgeSegment> patchInterfaceEdgeSegments( const NavierStokesHierarchicalMultiPatchDiscretization& nsd )
    {
        const topology::CombinatorialMap& cmap = nsd.H1_ss.basisComplex().parametricAtlas().cmap();
        const auto element = [&cmap]( const basis::TraceMeshSide& side ) {
            return topology::Face( topology::Dart( topology::lowestDartId( cmap, side.element ) ) );
        };
        std::vector<EdgeSegment> segments;
        for( const basis::TraceMeshInterface& frag : basis::patchTraceMeshInterfaces( nsd.H1_ss ) )
        {
            if( frag.type != basis::TraceMeshEntityType::PatchInterface or not frag.second.has_value() )
                throw std::logic_error( "A patch-interface fragment lacks its second side." );
            segments.push_back( { element( frag.first ),
                                  element( *frag.second ),
                                  fragmentParentPoint( frag.first, 0.0 ),
                                  fragmentParentPoint( frag.first, 1.0 ),
                                  fragmentParentPoint( *frag.second, 0.0 ),
                                  fragmentParentPoint( *frag.second, 1.0 ) } );
        }
        return segments;
    }

    namespace
    {
        // The H(div) component normal to side; std::invalid_argument for an unknown side.
        size_t normalComponent( const PatchSide side ) { return basis::elementSideFromId( sideId( side ) ).axis; }

        // The tensor indices of a 2d level space's functions in the first or last layer normal to side.
        SmallVector<std::variant<bool, size_t>, 3> sideLayer( const util::IndexVec& lengths, const PatchSide side )
        {
            switch( side )
            {
                case PatchSide::S0: return { size_t{ 0 }, true };
                case PatchSide::S1: return { lengths.at( 0 ) - 1, true };
                case PatchSide::T0: return { true, size_t{ 0 } };
                case PatchSide::T1: return { true, lengths.at( 1 ) - 1 };
            }
            throw std::invalid_argument( "Unknown patch side." );
        }

        template <typename Bases>
        void require2d( const Bases& scalar_bases )
        {
            if( scalar_bases.size() != 2 )
                throw std::invalid_argument( "Perpendicular H(div) functions need a 2d H(div) space." );
        }

        void sortUnique( std::vector<size_t>& ids )
        {
            std::ranges::sort( ids );
            ids.erase( std::ranges::unique( ids ).begin(), ids.end() );
        }

        const topology::HierarchicalMultiPatchCombinatorialMap&
            multipatchCMap( const NavierStokesHierarchicalMultiPatchDiscretization& nsd )
        {
            return nsd.H1_ss.basisComplex().parametricAtlas().cmap();
        }

        // Throws unless side is an unglued side of one of the patches.
        void requireBoundarySide( const NavierStokesHierarchicalMultiPatchDiscretization& nsd,
                                  const PatchSideRef& side )
        {
            const topology::HierarchicalMultiPatchCombinatorialMap& cmap = multipatchCMap( nsd );
            if( side.patch >= cmap.constituents().size() )
                throw std::out_of_range( "Patch is outside the discretization." );
            if( cmap.refinementLevels().front()->connections().contains( { side.patch, sideId( side.side ) } ) )
                throw std::invalid_argument( "The patch side is glued to another patch, not on the boundary." );
        }
    } // namespace

    std::vector<size_t> patchSidePerpendicularHDivFunctions( const basis::VectorConformingTPSplineSpace& hdiv,
                                                             const PatchSide side )
    {
        const size_t component = normalComponent( side );
        const auto& bases = hdiv.scalarTPBases();
        require2d( bases );
        const util::IndexVec lengths = getTPLengths( *bases.at( component ) );
        const size_t offset = component == 0 ? 0 : bases.at( 0 )->numFunctions();
        std::vector<size_t> out;
        util::iterateTensorProduct( lengths, { 0, 1 }, sideLayer( lengths, side ), [&]( const util::IndexVec& iv ) {
            out.push_back( util::flatten( iv, lengths ) + offset );
        } );
        sortUnique( out );
        return out;
    }

    std::vector<size_t>
        patchSidePerpendicularHDivFunctions( const basis::VectorConformingHierarchicalTPSplineSpace& hdiv,
                                             const PatchSide side )
    {
        const size_t component = normalComponent( side );
        const auto& bases = hdiv.scalarBases();
        require2d( bases );
        const basis::HierarchicalTPSplineSpace& normal = *bases.at( component );
        const size_t offset = component == 0 ? 0 : bases.at( 0 )->numFunctions();
        std::vector<size_t> out;
        for( size_t level = 0; level < normal.refinementLevels().size(); level++ )
        {
            const util::IndexVec lengths = getTPLengths( *normal.refinementLevels().at( level ) );
            const Eigen::SparseMatrix<double>& exop = normal.levelExtractionOperators().at( level );
            util::iterateTensorProduct( lengths, { 0, 1 }, sideLayer( lengths, side ), [&]( const util::IndexVec& iv ) {
                for( Eigen::SparseMatrix<double>::InnerIterator it( exop, util::flatten( iv, lengths ) ); it; ++it )
                    out.push_back( it.row() + offset );
            } );
        }
        sortUnique( out );
        return out;
    }

    std::vector<PatchSideRef> boundaryPatchSides( const NavierStokesHierarchicalMultiPatchDiscretization& nsd )
    {
        const topology::HierarchicalMultiPatchCombinatorialMap& cmap = multipatchCMap( nsd );
        std::vector<PatchSideRef> out;
        for( size_t patch = 0; patch < cmap.constituents().size(); patch++ )
            for( const PatchSide side : { PatchSide::S0, PatchSide::S1, PatchSide::T0, PatchSide::T1 } )
                if( not cmap.refinementLevels().front()->connections().contains( { patch, sideId( side ) } ) )
                    out.push_back( { patch, side } );
        return out;
    }

    std::vector<topology::Edge> patchSideEdges( const NavierStokesHierarchicalMultiPatchDiscretization& nsd,
                                                const PatchSideRef& side )
    {
        requireBoundarySide( nsd, side );
        const topology::HierarchicalMultiPatchCombinatorialMap& cmap = multipatchCMap( nsd );
        std::vector<topology::Edge> out;
        for( const topology::Edge& e : patchSideEdges( *cmap.constituents().at( side.patch ), side.side ) )
            out.emplace_back( cmap.dartRanges().toGlobalDart( side.patch, e.dart() ) );
        return out;
    }

    std::vector<topology::Dart::IndexType>
        patchSideElementDarts( const NavierStokesHierarchicalMultiPatchDiscretization& nsd, const PatchSideRef& side )
    {
        return elementDarts( multipatchCMap( nsd ), patchSideEdges( nsd, side ) );
    }

    std::vector<size_t>
        patchSidePerpendicularHDivFunctions( const NavierStokesHierarchicalMultiPatchDiscretization& nsd,
                                             const PatchSideRef& side )
    {
        requireBoundarySide( nsd, side );
        const auto& ids = nsd.HDIV_ss.functionIdMap().at( side.patch );
        std::vector<size_t> out;
        for( const size_t local :
             patchSidePerpendicularHDivFunctions( *nsd.HDIV_ss.constituents().at( side.patch ), side.side ) )
            out.push_back( ids.at( local ).first.id() );
        sortUnique( out );
        return out;
    }

}
