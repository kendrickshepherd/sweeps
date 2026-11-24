#pragma once
#include <ThbLevelDomains.hpp>
#include <ThbLocalSupport.hpp>
#include <MultiPatchSplineSpace.hpp>
#include <VectorConformingMultiPatchSplineSpace.hpp>
#include <VectorConformingTPSplineSpace.hpp>
#include <Cell.hpp>
#include <FunctionId.hpp>
#include <iterator>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

// Internal to the hierarchical spline spaces; not included by any public header.
namespace basis::detail
{
    /// @brief The leaves, Omega^level membership and 1d support tables shared by every level of one hierarchy.
    class ActivityWorkspace
    {
        public:
        /// @param leaf_elements  Level-local leaf cells per level, as leafElements( cmap ) returns them.
        /// @throws std::invalid_argument as topology::detail::levelDomains.
        ActivityWorkspace( const topology::HierarchicalTPCombinatorialMap& cmap,
                           std::vector<std::vector<topology::Cell>> leaf_elements )
            : mLeaves( std::move( leaf_elements ) ), mDomains( topology::detail::levelDomains( cmap, mLeaves ) )
        {}

        /// @param leaf_elements  Level-local leaf cells per level, as leafElements( cmap ) returns them.
        /// @throws std::invalid_argument as topology::detail::levelDomains.
        ActivityWorkspace( const topology::HierarchicalMultiPatchCombinatorialMap& cmap,
                           std::vector<std::vector<topology::Cell>> leaf_elements )
            : mLeaves( std::move( leaf_elements ) ), mDomains( topology::detail::levelDomains( cmap, mLeaves ) )
        {}

        const std::vector<std::vector<topology::Cell>>& leaves() const { return mLeaves; }
        const topology::detail::LevelDomains& domains() const { return mDomains; }
        TensorSupport::Cache& supportCache() { return mCache; }

        private:
        std::vector<std::vector<topology::Cell>> mLeaves;
        topology::detail::LevelDomains mDomains;
        TensorSupport::Cache mCache;
    };

    /// @brief The candidates of a level: every function on one of its leaves.
    template <typename LevelSpace>
    std::set<FunctionId> levelCandidates( const ActivityWorkspace& workspace,
                                          const size_t level,
                                          const LevelSpace& level_ss )
    {
        std::set<FunctionId> out;
        for( const topology::Cell& leaf : workspace.leaves().at( level ) )
        {
            const std::vector<FunctionId> conn = level_ss.connectivity( leaf );
            out.insert( conn.begin(), conn.end() );
        }
        return out;
    }

    /// @brief Whether every level cell in the support of a patch-local function lies in Omega^level.
    inline bool supportInDomain( const topology::detail::LevelDomains& domains,
                                 const size_t patch,
                                 const size_t level,
                                 const TensorSupport& support,
                                 const FunctionId& local )
    {
        return support.iterateCellsWhile(
            local, [&]( const TensorSupport::Indices& cell ) { return domains.contains( patch, level, cell ); } );
    }

    /// @brief Drops each candidate that has a representative among patch-local ids [offset, offset + n) whose
    /// support leaves Omega^level; support indexes those ids from zero.
    template <typename GlobalOf>
    void dropRepresentatives( const topology::detail::LevelDomains& domains,
                              const size_t patch,
                              const size_t level,
                              const TensorSupport& support,
                              const size_t offset,
                              const GlobalOf& global_of,
                              std::set<FunctionId>& active )
    {
        for( size_t local = 0; local < support.numFunctions(); local++ )
        {
            const auto it = active.find( global_of( offset + local ) );
            if( it != active.end() and not supportInDomain( domains, patch, level, support, FunctionId( local ) ) )
                active.erase( it );
        }
    }

    inline void requirePatches( const ActivityWorkspace& workspace, const size_t num_patches )
    {
        if( workspace.domains().numPatches() != num_patches )
            throw std::invalid_argument( "ActivityWorkspace and the level space have different patch counts" );
    }

    /// @brief The THB active functions of one refinement level: candidates on a level leaf whose level support
    /// lies in Omega^level.  Support is the level space's element incidence.
    /// @throws std::invalid_argument unless the workspace has one patch.
    /// @throws std::out_of_range for a level or support cell outside the workspace's hierarchy.
    inline std::set<FunctionId> levelActiveFunctions( ActivityWorkspace& workspace,
                                                      const size_t level,
                                                      const TPSplineSpace& level_ss )
    {
        requirePatches( workspace, 1 );
        std::set<FunctionId> active = levelCandidates( workspace, level, level_ss );
        const TensorSupport support( level_ss, workspace.supportCache() );
        for( auto it = active.begin(); it != active.end(); )
            it = supportInDomain( workspace.domains(), 0, level, support, *it ) ? std::next( it ) : active.erase( it );
        return active;
    }

    /// @brief As above; a shared function is kept only if every patch-local representative passes.
    /// @throws std::invalid_argument unless the workspace has the level space's patch count.
    /// @throws std::logic_error if a patch's function map and space disagree on the function count.
    inline std::set<FunctionId> levelActiveFunctions( ActivityWorkspace& workspace,
                                                      const size_t level,
                                                      const MultiPatchSplineSpace& level_ss )
    {
        requirePatches( workspace, level_ss.subSpaces().size() );
        std::set<FunctionId> active = levelCandidates( workspace, level, level_ss );
        for( size_t patch = 0; patch < level_ss.subSpaces().size(); patch++ )
        {
            const TensorSupport support( *level_ss.subSpaces().at( patch ), workspace.supportCache() );
            const std::vector<FunctionId>& to_global = level_ss.functionIdMap().at( patch );
            if( to_global.size() != support.numFunctions() )
                throw std::logic_error( "Patch function map and patch space differ in size" );
            dropRepresentatives( workspace.domains(), patch, level, support, 0,
                                 [&]( const size_t local ) { return to_global.at( local ); }, active );
        }
        return active;
    }

    /// @brief As above; patch-local vector ids are component blocks in scalarTPBases() order.
    /// @throws std::invalid_argument unless the workspace has the level space's patch count.
    /// @throws std::logic_error if a patch's function map and components disagree on the function count.
    inline std::set<FunctionId> levelActiveFunctions( ActivityWorkspace& workspace,
                                                      const size_t level,
                                                      const VectorConformingMultiPatchSplineSpace& level_ss )
    {
        requirePatches( workspace, level_ss.subSpaces().size() );
        std::set<FunctionId> active = levelCandidates( workspace, level, level_ss );
        for( size_t patch = 0; patch < level_ss.subSpaces().size(); patch++ )
        {
            const std::vector<std::pair<FunctionId, bool>>& to_global = level_ss.functionIdMap().at( patch );
            size_t offset = 0;
            for( const auto& component : level_ss.subSpaces().at( patch )->scalarTPBases() )
            {
                const TensorSupport support( *component, workspace.supportCache() );
                if( offset + support.numFunctions() > to_global.size() )
                    throw std::logic_error( "Patch function map is smaller than the patch's components" );
                dropRepresentatives( workspace.domains(), patch, level, support, offset,
                                     [&]( const size_t local ) { return to_global.at( local ).first; }, active );
                offset += support.numFunctions();
            }
            if( offset != to_global.size() )
                throw std::logic_error( "Patch function map is larger than the patch's components" );
        }
        return active;
    }
}
