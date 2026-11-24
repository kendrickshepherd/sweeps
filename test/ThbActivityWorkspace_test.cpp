#include <catch2/catch_test_macros.hpp>
#include "support/ThbActivityChecks.hpp"
#include "support/ThbActivityFixtures.hpp"
#include <ThbActiveFunctions.hpp>
#include <map>

using namespace basis;
using namespace topology;
using namespace thb_test;
using basis::detail::ActivityWorkspace;

namespace
{
    using Rep = std::pair<size_t, size_t>; // patch, patch-local id
    using MultiLevels = std::vector<std::shared_ptr<const MultiPatchSplineSpace>>;

    void refineCell( FixtureLevels& fixture, const size_t level, const size_t patch, const Index& ix )
    {
        if( fixture.leaves.at( level ).at( patch ).erase( ix ) != 1 )
            throw std::logic_error( "refineCell: not a leaf" );
        const Index& ratio = fixture.ratios.at( level ).at( patch );
        eachIndex( ratio, [&]( const Index& offset ) {
            Index child = offset;
            for( size_t axis = 0; axis < child.size(); axis++ ) child.at( axis ) += ratio.at( axis ) * ix.at( axis );
            fixture.leaves.at( level + 1 ).at( patch ).insert( child );
        } );
    }

    MultiLevels h1Levels( const FixtureLevels& fixture )
    {
        MultiLevels levels;
        for( const auto& patches : fixture.patches )
            levels.push_back( std::make_shared<const MultiPatchSplineSpace>(
                buildH1MultiPatchSplineSpace( patches, fixture.connections ) ) );
        return levels;
    }

    void requireBuiltLeaves( const HierarchicalMultiPatchSplineSpace& h1, const FixtureLevels& fixture )
    {
        LeafIndices actual( fixture.leaves.size(), std::vector<std::set<Index>>( fixture.patches.front().size() ) );
        for( const auto& info : leafElementInfos( h1.basisComplex().parametricAtlas().cmap() ) )
            actual.at( info.level ).at( info.patch ).insert( Index( info.indices.begin(), info.indices.end() ) );
        REQUIRE( actual == fixture.leaves );
    }

    // Independent of LevelDomains; valid when only level 0 is refined: a level-1 cell is outside Omega^1
    // iff its parent is a level-0 leaf.
    bool inOmega1( const FixtureLevels& fixture, const size_t patch, const SmallVector<size_t, 3>& cell )
    {
        Index parent;
        for( size_t axis = 0; axis < cell.size(); axis++ )
            parent.push_back( cell.at( axis ) / fixture.ratios.front().at( patch ).at( axis ) );
        return fixture.leaves.front().at( patch ).count( parent ) == 0;
    }

    std::map<Rep, bool> representativesInOmega1( const MultiPatchSplineSpace& level1, const FixtureLevels& fixture )
    {
        std::map<Rep, bool> out;
        for( size_t patch = 0; patch < level1.subSpaces().size(); patch++ )
        {
            const auto supports = tensorCellSupports( *level1.subSpaces().at( patch ) );
            for( size_t local = 0; local < supports.size(); local++ )
            {
                bool inside = true;
                for( const auto& cell : supports.at( local ) ) inside = inside and inOmega1( fixture, patch, cell );
                out.emplace( Rep{ patch, local }, inside );
            }
        }
        return out;
    }

    // Representatives in scan order: patch, then patch-local id.
    std::map<FunctionId, std::vector<Rep>> representatives( const MultiPatchSplineSpace& level_ss )
    {
        std::map<FunctionId, std::vector<Rep>> out;
        for( size_t patch = 0; patch < level_ss.functionIdMap().size(); patch++ )
            for( size_t local = 0; local < level_ss.functionIdMap().at( patch ).size(); local++ )
                out[level_ss.functionIdMap().at( patch ).at( local )].push_back( { patch, local } );
        return out;
    }

    std::set<FunctionId> functionsOnLeaves( const MultiPatchSplineSpace& level_ss, const FixtureLevels& fixture,
                                            const size_t level, const size_t patch )
    {
        const auto& cmap =
            dynamic_cast<const MultiPatchCombinatorialMap&>( level_ss.basisComplex().parametricAtlas().cmap() );
        std::set<FunctionId> out;
        for( const auto& ix : fixture.leaves.at( level ).at( patch ) )
        {
            const Cell leaf( cmap.toGlobalDart( patch, tensorCell( *cmap.constituents().at( patch ), ix ).dart() ),
                             cmap.dim() );
            for( const auto& fid : level_ss.connectivity( leaf ) ) out.insert( fid );
        }
        return out;
    }

    struct Production
    {
        std::set<FunctionId> direct, stored;
    };

    Production level1Activity( const HierarchicalMultiPatchSplineSpace& h1 )
    {
        const auto& cmap = h1.basisComplex().parametricAtlas().cmap();
        ActivityWorkspace workspace( cmap, leafElements( cmap ) );
        Production out{ basis::detail::levelActiveFunctions( workspace, 1, *h1.refinementLevels().at( 1 ) ), {} };
        out.stored = storedGlobalSets( fidsToRefinementLevelFids( h1 ), h1.refinementLevels().size() ).at( 1 );
        return out;
    }

    void checkAllSpaces( const HierarchicalMultiPatchSplineSpace& h1, const std::string& name )
    {
        const auto hdiv = buildHDivHierarchicalMultiPatchSplineSpace( h1 );
        const auto hcurl = buildHCurlHierarchicalMultiPatchSplineSpace( h1 );
        const auto l2 = buildL2HierarchicalMultiPatchSplineSpace( hdiv );
        ActivityReport report;
        CHECK_NOTHROW( checkActivity( h1, name + " H1", report ) );
        CHECK_NOTHROW( checkActivity( hdiv, name + " Hdiv", report ) );
        CHECK_NOTHROW( checkActivity( hcurl, name + " Hcurl", report ) );
        CHECK_NOTHROW( checkActivity( l2, name + " L2", report ) );
        CHECK( report.levels == 4 * h1.refinementLevels().size() );
    }

    template <typename Callable>
    void requireThrows( Callable&& call, const std::string& type )
    {
        try
        {
            call();
        }
        catch( const std::invalid_argument& )
        {
            CHECK( type == "invalid_argument" );
            return;
        }
        catch( const std::out_of_range& )
        {
            CHECK( type == "out_of_range" );
            return;
        }
        catch( const std::exception& e )
        {
            FAIL_CHECK( "Expected " + type + ", got: " + e.what() );
            return;
        }
        FAIL_CHECK( "Expected " + type );
    }
}

TEST_CASE( "A coarse corner-only patch rejects the junction functions of an L-shaped refinement", "[thb_workspace]" )
{
    for( const size_t dim : { 2, 3 } )
    {
        CAPTURE( dim );
        FixtureSpec spec;
        spec.dim = dim;
        spec.patches = 4;
        spec.cells.assign( dim, 1 );
        spec.ratios = { Index( dim, 2 ) };
        spec.marks = "none";
        spec.permutation = dim == 2 ? Permutation::Flip1d : Permutation::ZeroToZero;
        auto fixture = fixtureLevels( spec );
        // Patches 1 and 2 share faces with patch 0; patch 3 meets patch 0 only at the junction.
        for( const auto& [side, other] : fixture.connections )
            REQUIRE_FALSE( ( side.constituent_id == 0 and other.second.constituent_id == 3 ) );
        for( const size_t patch : { 0, 1, 2 } ) refineCell( fixture, 0, patch, Index( dim, 0 ) );
        const auto levels = h1Levels( fixture );
        const auto h1 = buildHierarchicalSplineSpace( levels, multiLeaves( fixture, levels ) );
        requireBuiltLeaves( h1, fixture );

        const MultiPatchSplineSpace& level1 = *levels.at( 1 );
        const auto inside = representativesInOmega1( level1, fixture );
        const auto on_patch0_leaves = functionsOnLeaves( level1, fixture, 1, 0 );
        const Production production = level1Activity( h1 );
        size_t junction = 0;
        for( const auto& [global, reps] : representatives( level1 ) )
        {
            std::set<size_t> patches;
            bool others_inside = true, patch3_outside = false;
            for( const auto& rep : reps )
            {
                patches.insert( rep.first );
                if( rep.first == 3 ) patch3_outside = patch3_outside or not inside.at( rep );
                else others_inside = others_inside and inside.at( rep );
            }
            if( not( patches.count( 0 ) and patches.count( 3 ) ) ) continue;
            junction++;
            CAPTURE( global.id() );
            CHECK( patches == std::set<size_t>{ 0, 1, 2, 3 } );
            CHECK( on_patch0_leaves.count( global ) == 1 );
            CHECK( others_inside );
            CHECK( patch3_outside );
            CHECK( production.direct.count( global ) == 0 );
            CHECK( production.stored.count( global ) == 0 );
        }
        CHECK( junction == ( dim == 2 ? 1 : 4 ) );
        checkAllSpaces( h1, "L-shaped" );
    }
}

TEST_CASE( "Each same-patch representative of a self-glued function is tested", "[thb_workspace]" )
{
    using Side = MultiPatchCombinatorialMap::ConstituentSide;
    for( const auto& [dim, permutation] :
         { std::pair{ size_t{ 2 }, Permutation::Flip1d }, std::pair{ size_t{ 3 }, Permutation::ZeroToOne } } )
    {
        size_t earlier_only = 0, later_only = 0;
        for( const bool refine_low : { true, false } )
        {
            CAPTURE( dim, static_cast<int>( permutation ), refine_low );
            FixtureSpec spec;
            spec.dim = dim;
            spec.marks = "none";
            spec.ratios = { Index( dim, 2 ) };
            if( dim == 3 ) spec.cells = { 2, 1, 1 };
            auto fixture = fixtureLevels( spec );
            fixture.connections.emplace( Side{ 0, 0 }, std::make_pair( permutation, Side{ 0, 1 } ) );
            fixture.connections.emplace( Side{ 0, 1 }, std::make_pair( permutation, Side{ 0, 0 } ) );
            // Refine the level-0 column at one glued side of axis 0.
            const auto column = fixture.leaves.front().front();
            for( const auto& ix : column )
                if( ix.front() == ( refine_low ? 0 : spec.cells.front() - 1 ) ) refineCell( fixture, 0, 0, ix );
            const auto levels = h1Levels( fixture );
            const auto h1 = buildHierarchicalSplineSpace( levels, multiLeaves( fixture, levels ) );
            requireBuiltLeaves( h1, fixture );

            const MultiPatchSplineSpace& level1 = *levels.at( 1 );
            const auto inside = representativesInOmega1( level1, fixture );
            const auto candidates = functionsOnLeaves( level1, fixture, 1, 0 );
            const Production production = level1Activity( h1 );
            for( const auto& [global, reps] : representatives( level1 ) )
            {
                if( reps.size() != 2 or not candidates.count( global ) ) continue;
                const bool first = inside.at( reps.front() ), second = inside.at( reps.back() );
                if( first == second ) continue;
                ( first ? later_only : earlier_only )++;
                CAPTURE( global.id() );
                CHECK( production.direct.count( global ) == 0 );
                CHECK( production.stored.count( global ) == 0 );
            }
            checkAllSpaces( h1, "self-glued" );
        }
        CAPTURE( dim, earlier_only, later_only );
        CHECK( earlier_only > 0 );
        CHECK( later_only > 0 );
    }
}

TEST_CASE( "Activity workspaces own their leaves and refuse mismatched level spaces", "[thb_workspace]" )
{
    FixtureSpec spec;
    spec.marks = "jump";
    spec.ratios = { { 2, 2 } };
    const auto tp_fixture = fixtureLevels( spec );
    std::vector<std::shared_ptr<const TPSplineSpace>> tp_levels;
    for( const auto& patches : tp_fixture.patches ) tp_levels.push_back( patches.front() );
    const auto tp = buildHierarchicalSplineSpace( tp_levels, tensorLeaves( tp_fixture ) );
    const auto& tp_cmap = tp.basisComplex().parametricAtlas().cmap();

    spec.patches = 2;
    const auto mp_fixture = fixtureLevels( spec );
    const auto mp_levels = h1Levels( mp_fixture );
    const auto mp = buildHierarchicalSplineSpace( mp_levels, multiLeaves( mp_fixture, mp_levels ) );
    const auto& mp_cmap = mp.basisComplex().parametricAtlas().cmap();
    const auto mp_hdiv = buildHDivHierarchicalMultiPatchSplineSpace( mp );
    const auto& vector_levels = mp_hdiv.refinementLevels();

    ActivityWorkspace tp_workspace( tp_cmap, leafElements( tp_cmap ) );
    ActivityWorkspace mp_workspace( mp_cmap, leafElements( mp_cmap ) );
    CHECK( tp_workspace.leaves() == leafElements( tp_cmap ) );
    CHECK( mp_workspace.leaves() == leafElements( mp_cmap ) );
    CHECK( tp_workspace.domains().numPatches() == 1 );
    CHECK( mp_workspace.domains().numPatches() == 2 );

    // Direct results equal the frozen reference; one 1d table per distinct component space, reused by later calls.
    const auto tp_leaves = leafElements( tp_cmap );
    std::set<std::shared_ptr<const BSplineSpace1d>> components;
    for( size_t level = 0; level < tp_levels.size(); level++ )
    {
        const auto expected = referenceLevelActiveFunctions( tp_cmap, tp_leaves, level, *tp_levels.at( level ) );
        std::set<FunctionId> direct;
        CHECK_NOTHROW( direct = basis::detail::levelActiveFunctions( tp_workspace, level, *tp_levels.at( level ) ) );
        CHECK_NOTHROW( requireSameActiveFunctions( expected, direct, "TP level " + std::to_string( level ) + " direct" ) );
        for( const auto& c : tensorProductComponentSplines( *tp_levels.at( level ) ) ) components.insert( c );
    }
    CHECK( tp_workspace.supportCache().size() == components.size() );
    CHECK_NOTHROW( basis::detail::levelActiveFunctions( tp_workspace, 0, *tp_levels.front() ) );
    CHECK( tp_workspace.supportCache().size() == components.size() );

    using basis::detail::levelActiveFunctions;
    requireThrows( [&] { levelActiveFunctions( tp_workspace, 0, *mp_levels.front() ); }, "invalid_argument" );
    requireThrows( [&] { levelActiveFunctions( mp_workspace, 0, *tp_levels.front() ); }, "invalid_argument" );
    ActivityWorkspace one_patch( tp_cmap, leafElements( tp_cmap ) );
    requireThrows( [&] { levelActiveFunctions( one_patch, 0, *vector_levels.front() ); }, "invalid_argument" );
    requireThrows( [&] { levelActiveFunctions( tp_workspace, tp_levels.size(), *tp_levels.back() ); },
                   "out_of_range" );
    requireThrows( [&] { levelActiveFunctions( mp_workspace, mp_levels.size(), *mp_levels.back() ); },
                   "out_of_range" );
    requireThrows( [&] { levelActiveFunctions( mp_workspace, vector_levels.size(), *vector_levels.back() ); },
                   "out_of_range" );

    auto extra = leafElements( mp_cmap );
    extra.emplace_back();
    requireThrows( [&] { ActivityWorkspace bad( mp_cmap, extra ); }, "invalid_argument" );
    auto short_tp = leafElements( tp_cmap );
    short_tp.pop_back();
    requireThrows( [&] { ActivityWorkspace bad( tp_cmap, short_tp ); }, "invalid_argument" );
}
