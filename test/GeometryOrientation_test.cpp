// Item 1, step 10.8, increment 5 (outstanding_issues.txt): every Navier-Stokes discretization samples det( dx/ds )
// at construction and refuses a sample that is not positive and finite.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <NavierStokesDiscretization.hpp>
#include <KnotVector.hpp>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Catch::Matchers::ContainsSubstring;
using Catch::Matchers::Message;
using Catch::Matchers::MessageMatches;

namespace
{
    constexpr size_t p = 2;
    using Map = std::function<Eigen::Vector2d( double, double )>;
    using Marks = std::vector<std::vector<std::pair<size_t, size_t>>>;
    using Builder = std::pair<std::string, std::function<void()>>;

    std::vector<double> openKnots( const size_t n_cells )
    {
        std::vector<double> knots( p, 0.0 );
        for( size_t i = 0; i <= n_cells; i++ ) knots.push_back( double( i ) );
        knots.insert( knots.end(), p, double( n_cells ) );
        return knots;
    }

    std::vector<double> greville( const std::vector<double>& knots )
    {
        std::vector<double> out;
        for( size_t k = 0; k + p + 1 < knots.size(); k++ )
        {
            double sum = 0.0;
            for( size_t i = k + 1; i <= k + p; i++ ) sum += knots.at( i );
            out.push_back( sum / p );
        }
        return out;
    }

    // F at the Greville points of n_s x n_t unit cells, s fastest: F itself when F is affine.
    api::PatchGeometry geometry( const size_t n_s, const size_t n_t, const Map& F )
    {
        const std::vector<double> ks = openKnots( n_s );
        const std::vector<double> kt = openKnots( n_t );
        const std::vector<double> gs = greville( ks );
        const std::vector<double> gt = greville( kt );
        Eigen::MatrixXd cpts( 2, gs.size() * gt.size() );
        for( size_t j = 0; j < gt.size(); j++ )
            for( size_t i = 0; i < gs.size(); i++ ) cpts.col( i + gs.size() * j ) = F( gs.at( i ), gt.at( j ) );
        return { basis::KnotVector( ks, 1e-10 ), basis::KnotVector( kt, 1e-10 ), p, p, cpts };
    }

    const Map identity = []( double s, double t ) { return Eigen::Vector2d( s, t ); };

    // 3 x 2 cells.  Control point ( s 4, t 0 ) is supported on element ( 2, 0 ) only; moving it from ( 3, 0 ) to
    // ( 0, 0 ) gives det = 1 - 6 u ( 1 - v )^2 there, -1.08333 at the sample ( 1/2, 1/6 ), and 1 elsewhere.
    api::PatchGeometry cornerFold()
    {
        api::PatchGeometry g = geometry( 3, 2, identity );
        g.control_points.col( 4 ) << 0.0, 0.0;
        return g;
    }

    // Each class built from one patch; NURBS with the given weights.  The multipatch message has a patch prefix.
    std::vector<Builder> everyClass( const api::PatchGeometry& g, const Eigen::VectorXd& w, const Marks& marks )
    {
        std::vector<std::vector<api::PatchElement>> patch_marks;
        for( const auto& level : marks )
        {
            patch_marks.emplace_back();
            for( const auto& [i, j] : level ) patch_marks.back().push_back( { 0, i, j } );
        }
        const auto& [ks, kt, ds, dt, c] = g;
        return {
            { "TP", [=] { api::NavierStokesTPDiscretization( ks, kt, ds, dt, c ); } },
            { "NURBS TP", [=] { api::NURBSNavierStokesTPDiscretization( ks, kt, ds, dt, c, w ); } },
            { "hierarchical", [=] { api::NavierStokesHierarchicalDiscretization( ks, kt, ds, dt, c, marks ); } },
            { "NURBS hierarchical",
              [=] { api::NURBSNavierStokesHierarchicalDiscretization( ks, kt, ds, dt, c, w, marks ); } },
            { "adaptive local",
              [=] { api::AdaptiveLocalNavierStokesHierarchicalDiscretization( ks, kt, ds, dt, c, marks ); } },
            { "NURBS adaptive local",
              [=] { api::NURBSAdaptiveLocalNavierStokesHierarchicalDiscretization( ks, kt, ds, dt, c, w, marks ); } },
            { "multipatch",
              [=] { api::NavierStokesHierarchicalMultiPatchDiscretization( { g }, {}, patch_marks ); } } };
    }

    std::string prefix( const std::string& name ) { return name == "multipatch" ? "Patch 0: " : ""; }

    Eigen::VectorXd unitWeights( const api::PatchGeometry& g )
    {
        return Eigen::VectorXd::Ones( g.control_points.cols() );
    }
}

TEST_CASE( "Orientation: an identity geometry builds in every class", "[orientation]" )
{
    const api::PatchGeometry g = geometry( 3, 2, identity );
    for( const auto& [name, build] : everyClass( g, unitWeights( g ), { { { 2, 0 } } } ) )
    {
        INFO( name );
        CHECK_NOTHROW( build() );
    }
}

TEST_CASE( "Orientation: a fold in one element is refused by every class, which names it", "[orientation]" )
{
    // The folded element is refined: the sample is on level 0, whatever the leaves.
    const api::PatchGeometry g = cornerFold();
    for( const auto& [name, build] : everyClass( g, unitWeights( g ), { { { 2, 0 } } } ) )
    {
        INFO( name );
        CHECK_THROWS_MATCHES( build(),
                              std::invalid_argument,
                              Message( prefix( name ) + "det( dx/ds ) = -1.08333 at a sample point of level 0 element "
                                                        "( 2, 0 ); the geometry must preserve orientation." ) );
    }
}

TEST_CASE( "Orientation: a reflected patch is refused by every class", "[orientation]" )
{
    const api::PatchGeometry g = geometry( 2, 2, []( double s, double t ) { return Eigen::Vector2d( s, 2.0 - t ); } );
    for( const auto& [name, build] : everyClass( g, unitWeights( g ), {} ) )
    {
        INFO( name );
        CHECK_THROWS_MATCHES( build(),
                              std::invalid_argument,
                              MessageMatches( ContainsSubstring( prefix( name ) + "det( dx/ds ) = -1 at" ) ) );
    }
}

TEST_CASE( "Orientation: nonfinite samples are refused by every class", "[orientation]" )
{
    api::PatchGeometry nan = geometry( 3, 2, identity );
    nan.control_points( 0, 4 ) = std::numeric_limits<double>::quiet_NaN();
    for( const auto& [name, build] : everyClass( nan, unitWeights( nan ), {} ) )
    {
        INFO( name + ", NaN control point" );
        // Multipatch refuses it earlier, in its geometry check.
        CHECK_THROWS_MATCHES( build(),
                              std::invalid_argument,
                              Message( name == "multipatch"
                                           ? "Control points must be finite."
                                           : "det( dx/ds ) = nan at a sample point of level 0 element ( 2, 0 ); the "
                                             "geometry must preserve orientation." ) );
    }

    // Positive, but det overflows.
    api::PatchGeometry huge = geometry( 3, 2, identity );
    huge.control_points *= 1e200;
    for( const auto& [name, build] : everyClass( huge, unitWeights( huge ), {} ) )
    {
        INFO( name + ", geometry scaled by 1e200" );
        CHECK_THROWS_MATCHES( build(),
                              std::invalid_argument,
                              MessageMatches( ContainsSubstring( prefix( name ) + "det( dx/ds ) = inf at" ) ) );
    }
}

TEST_CASE( "Orientation: rational classes sample the rational map", "[orientation]" )
{
    // Control point ( s 2, t 1 ) moved from ( 1.5, 0.5 ) to ( 1.5, 3 ): the polynomial map fails the sample; with
    // weight 0.1 on that point the rational map's least det on a 41 x 41 grid per element was 0.43 (probe).
    api::PatchGeometry g = geometry( 3, 2, identity );
    g.control_points.col( 2 + 5 * 1 ) << 1.5, 3.0;
    Eigen::VectorXd w = unitWeights( g );
    w( 2 + 5 * 1 ) = 0.1;
    for( const auto& [name, build] : everyClass( g, w, {} ) )
    {
        INFO( name );
        if( name.find( "NURBS" ) == std::string::npos )
            CHECK_THROWS_AS( build(), std::invalid_argument );
        else
            CHECK_NOTHROW( build() );
    }
}

TEST_CASE( "Orientation: a geometry whose dx/ds is not square is not checked", "[orientation]" )
{
    // A reflected patch lifted to z = 0.
    api::PatchGeometry g = geometry( 2, 2, []( double s, double t ) { return Eigen::Vector2d( s, 2.0 - t ); } );
    g.control_points.conservativeResize( 3, Eigen::NoChange );
    g.control_points.row( 2ul ).setZero();
    for( const auto& [name, build] : everyClass( g, unitWeights( g ), {} ) )
    {
        INFO( name );
        CHECK_NOTHROW( build() );
    }
}

TEST_CASE( "Orientation: multipatch refusals name the patch", "[orientation]" )
{
    const auto two = []( const Map& F0, const Map& F1 ) {
        return api::NavierStokesHierarchicalMultiPatchDiscretization(
            { geometry( 2, 2, F0 ), geometry( 3, 2, F1 ) },
            { { { 0, api::PatchSide::S1 }, { 1, api::PatchSide::S0 } } },
            {} );
    };
    const Map left = identity;
    const Map right = []( double s, double t ) { return Eigen::Vector2d( 2.0 + 1.5 * s, t ); };
    const Map folded = []( double s, double t ) { return Eigen::Vector2d( 2.0 - 1.5 * s, t ); };
    const auto flip = []( const Map& F ) {
        return Map( [F]( double s, double t ) { return Eigen::Vector2d( F( s, t )( 0 ), 2.0 - F( s, t )( 1 ) ); } );
    };

    CHECK_NOTHROW( two( left, right ) );
    // Both reflected: the interface agrees, patch 0 is refused first.
    CHECK_THROWS_MATCHES( two( flip( left ), flip( right ) ),
                          std::invalid_argument,
                          MessageMatches( ContainsSubstring( "Patch 0: det( dx/ds ) = -1 at" ) ) );
    // One reflected: the shared coefficient check, which runs first, refuses it.
    CHECK_THROWS_MATCHES( two( left, flip( right ) ),
                          std::invalid_argument,
                          Message( "Patch geometries disagree on a shared H1 coefficient." ) );
    // Patch 1 folded back over patch 0.
    CHECK_THROWS_MATCHES( two( left, folded ),
                          std::invalid_argument,
                          MessageMatches( ContainsSubstring( "Patch 1: det( dx/ds ) = -1.5 at" ) ) );
}
