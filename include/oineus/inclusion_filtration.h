#pragma once

#include <vector>
#include <map>
#include <unordered_map>
#include <iterator>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <tuple>

#include <algorithm>

#include "timer.h"
#include "simplex.h"
#include "filtration.h"
#include "diagram.h"
#include "decomposition.h"
#include "params.h"

namespace oineus {

template<class Cell_, class Real_>
class InclusionFiltration {
public:
    using Cell = Cell_;
    using Real = Real_;
    using Fil = Filtration<Cell, Real>;
    using Int = typename Cell::Int;
    using BoundaryMatrix = typename VRUDecomposition<Int>::MatrixData;

    InclusionFiltration() = default;

    InclusionFiltration(const Fil& fil_domain,
            const Fil& fil_codomain,
            int n_threads = 1)
            :
            fil_domain_(fil_domain),
            fil_codomain_(fil_codomain),
            n_threads_(n_threads)
    {
        check_sizes();
        if (fil_domain_.negate() != fil_codomain_.negate())
            throw std::runtime_error("induced matching: both filtrations must be sublevel, or both superlevel (negate)");
        // both filtrations are on the same complex: find each codomain cell in the domain
        // once (by vertex set, so the two may use different encodings of the same cells)
        codomain_to_domain_ = map_sorted_ids(fil_codomain_, fil_domain_, {}, n_threads_);
        for(size_t i = 0; i < codomain_to_domain_.size(); ++i) {
            if (codomain_to_domain_[i] < 0)
                throw std::runtime_error("induced matching: the two filtrations must be filtrations of the same complex, but "
                        + describe_cell(fil_codomain_, i) + " of the containing filtration is not in the included one");
            // the included complex at every threshold is a subcomplex of the containing one
            Real f = fil_domain_.value_by_sorted_id(codomain_to_domain_[i]);
            Real g = fil_codomain_.value_by_sorted_id(i);
            if (fil_domain_.negate() ? g < f : g > f) {
                std::stringstream ss;
                ss.precision(std::numeric_limits<Real>::max_digits10);
                ss << "induced matching: every cell must enter the containing filtration no later than the included one, but "
                   << describe_cell(fil_codomain_, i) << " of the containing filtration has value " << g
                   << " there and " << f << " in the included one";
                throw std::runtime_error(ss.str());
            }
        }
    }

    void check_sizes()
    {
        if (fil_domain_.max_dim() != fil_codomain_.max_dim())
            throw std::runtime_error("not supported");

        for(dim_type d = 0 ; d <= fil_domain_.max_dim() ; ++d) {
            if (fil_domain_.size_in_dimension(d) != fil_codomain_.size_in_dimension(d))
                throw std::runtime_error("not supported");
        }
    }

    size_t size() const { return fil_domain_.size(); }

    size_t dim_first(dim_type d) const { return fil_domain_.dim_first(d); }
    size_t dim_last(dim_type d) const { return fil_domain_.dim_last(d); }

    size_t size_in_dimension(dim_type d) const
    {
        if (d > max_dim())
            return 0;
        Int result = dim_last(d) - dim_first(d) + 1;
        if (result < 0)
            throw std::runtime_error("dim_last less than dim_first");
        return static_cast<size_t>(result);
    }

    dim_type max_dim() const { return fil_domain_.max_dim(); }

    size_t row_index(Int i, bool dualize) const { return fil_domain_.index_in_filtration(i, dualize); }
    size_t col_index(Int i, bool dualize) const { return fil_codomain_.index_in_filtration(i, dualize); }

    Real row_value(Int i) const { return fil_domain_.value_by_sorted_id(i); }
    Real col_value(Int i) const { return fil_codomain_.value_by_sorted_id(i); }

    dim_type dim_by_sorted_id(Int i) const { return fil_domain_.dim_by_sorted_id(i); }

    BoundaryMatrix boundary_matrix_full() const
    {
        CALI_CXX_MARK_FUNCTION;

        BoundaryMatrix result;
        result.reserve(size());

        for(dim_type d = 0 ; d <= max_dim() ; ++d) {
            auto m = boundary_matrix_in_dimension(d);
            result.insert(result.end(), std::make_move_iterator(m.begin()), std::make_move_iterator(m.end()));
        }

        return result;
    }

    // Columns: the codomain's cells of dimension d, in codomain order. Rows: their facets, as
    // domain sorted_ids. Built from the codomain's own boundary matrix (rows in codomain
    // sorted_ids) with every row index sent through codomain_to_domain_.
    BoundaryMatrix boundary_matrix_in_dimension(dim_type d) const
    {
        BoundaryMatrix result = fil_codomain_.boundary_matrix_in_dimension(d, n_threads_);
        for(auto& col : result) {
            for(auto& row : col)
                row = codomain_to_domain_[row];
            std::sort(col.begin(), col.end());
        }
        return result;
    }

    bool domain_negate() const { return fil_domain_.negate(); }
    bool codomain_negate() const { return fil_codomain_.negate(); }

    template<typename C, typename R>
    friend std::ostream& operator<<(std::ostream&, const InclusionFiltration<C, R>&);
private:
    Fil fil_domain_;
    Fil fil_codomain_;
    int n_threads_ {1};
    // codomain sorted_id -> domain sorted_id of the same cell
    std::vector<Int> codomain_to_domain_;
};

template<typename C, typename R>
std::ostream& operator<<(std::ostream& out, const InclusionFiltration<C, R>& fil)
{
    out << "InclusionFiltration(size = " << fil.size() << ", " << "\ncells = [";
    dim_type d = 0;
    for(const auto& sigma: fil.cells()) {
        if (sigma.dim() == d) {
            out << "\n# Dimension: " << d++ << "\n";
        }
        out << sigma << ",\n";
    }
    if (fil.size() == 0)
        out << "\n";
    out << ", dim_first = [";
    for(auto x: fil.dim_first())
        out << x << ",";
    out << "]\n";
    out << ", dim_last = [";
    for(auto x: fil.dim_last())
        out << x << ",";
    out << "]\n";
    out << ");";
    return out;
}

template<class P>
std::unordered_map<P, P> compose_matchings(const std::unordered_map<P, P>& a_to_b, const std::unordered_map<P, P>& b_to_c)
{
    std::unordered_map<P, P> a_to_c;

    for(const auto& [a, b]: a_to_b) {
        auto b_to_c_iter = b_to_c.find(b);
        if (b_to_c_iter != b_to_c.end())
            a_to_c[a] = b_to_c_iter->second;
    }

    return a_to_c;
}

// Image persistence of H(domain) -> H(codomain). dcmp is the reduced image matrix: columns are
// codomain cells in codomain order, rows are domain sorted_ids. dcmp_domain is the reduced
// domain filtration. A bar is born at a domain cell's value and dies at a codomain cell's value.
template<class Cell, class Real>
Diagrams<Real> get_image_diagram(const VRUDecomposition<typename Cell::Int>& dcmp,
        const VRUDecomposition<typename Cell::Int>& dcmp_domain,
        InclusionFiltration<Cell, Real>& fil, bool include_inf_points)
{
    using Int = typename Cell::Int;

    if (not dcmp.is_reduced or not dcmp_domain.is_reduced)
        throw std::runtime_error("Cannot compute diagram from non-reduced matrix, call reduce_parallel");
    if (dcmp.dualize() or dcmp_domain.dualize())
        throw std::runtime_error("get_image_diagram: only homology (dualize = false) is supported");
    // both are read from their R columns
    if (dcmp.is_pivots_only() or dcmp_domain.is_pivots_only())
        throw std::runtime_error("get_image_diagram: R is unavailable after diagram-only reduction");

    Diagrams<Real> result = fil.size() == 0 ? Diagrams<Real>() : Diagrams<Real>(fil.max_dim());

    const bool negate = fil.domain_negate();
    std::vector<char> is_pivot_row(fil.size(), 0);

    for(size_t col_idx = 0 ; col_idx < dcmp.n_cols_total() ; ++col_idx) {
        if (dcmp.r_is_zero(col_idx))
            continue;

        // finite point
        Int birth_idx = dcmp.r_low(col_idx);
        Int death_idx = col_idx;
        is_pivot_row[birth_idx] = 1;

        Real birth = fil.row_value(birth_idx);
        Real death = fil.col_value(death_idx);

        // the class dies in the codomain no later than it is born in the domain
        // (codomain values can be smaller): no bar
        if (negate ? birth <= death : birth >= death)
            continue;

        result.add_point(fil.dim_by_sorted_id(birth_idx), birth, death, birth_idx, death_idx);
    }

    if (include_inf_points) {
        // a domain cycle (positive cell) whose class never becomes a boundary in the codomain
        for(size_t birth_idx = 0 ; birth_idx < fil.size() ; ++birth_idx) {
            if (is_pivot_row[birth_idx] or not dcmp_domain.is_positive(birth_idx))
                continue;

            Int death_idx = std::numeric_limits<Int>::max();

            dim_type dim = fil.dim_by_sorted_id(birth_idx);

            Real birth = fil.row_value(birth_idx);
            Real death = std::numeric_limits<Real>::infinity();
            if (negate)
                death = -death;

            result.add_point(dim, birth, death, birth_idx, death_idx);
        }
    }

    return result;
}

template<class Cell, class Real>
auto get_induced_matching(const Filtration<Cell, Real>& fil_domain, const Filtration<Cell, Real>& fil_codomain, dim_type result_dim = static_cast<dim_type >(-1), int n_threads = 1)
/**
 *
 * @tparam Cell Class of cells in Filtration, usually Simplex
 * @tparam Real Class of real values in Filtration
 * @param fil_domain domain of the inclusion
 * @param fil_codomain codomain of the inclusion
 * @return Partial matching of barcodes of fil_domain and fil_codomain. Each bar is represented as DgmPoint<size_t>
 */
{
    using Int = typename Cell::Int;
    using Bar = DgmPoint<Real>;
    using MatchingInDimension = std::unordered_map<Bar, Bar>;
    using Matching = std::map<dim_type, MatchingInDimension>;
    using Decomposition = VRUDecomposition<Int>;

    Matching induced_matching;

    if (fil_domain.size() != fil_codomain.size())
        throw std::runtime_error("bad sizes");

    if (fil_domain.size() == 0)
        return induced_matching;

    InclusionFiltration<Cell, Real> ifil(fil_domain, fil_codomain, n_threads);

    bool dualize = false;

    ReductionParams params;
    params.n_threads = n_threads;
    params.use_clearing = true;
    params.compute_v = params.compute_u = false;

    // Pass n_threads to dcmp_dom so boundary construction honors the caller's thread count;
    // dcmp_dom retains R (get_image_diagram queries dcmp_dom.is_positive), whereas dcmp_cod
    // only extracts its diagram (reads _pivots), so it can use the pivots-only fused reduction.
    Decomposition dcmp_dom(fil_domain, dualize, n_threads);
    dcmp_dom.reduce(params);
    Decomposition dcmp_cod = Decomposition::reduce_from_filtration_fused(fil_codomain, params, dualize);

    Decomposition dcmp_image(ifil.boundary_matrix_full(), fil_domain.size());
    params.use_clearing = false;

    dcmp_image.reduce(params);

    bool include_infinite_points = true;

    auto image_diagrams = get_image_diagram(dcmp_image, dcmp_dom, ifil, include_infinite_points);
    auto domain_diagrams = dcmp_dom.diagram(fil_domain, include_infinite_points);
    auto codomain_diagrams = dcmp_cod.diagram(fil_codomain, include_infinite_points);

    // a enters before b in filtration order
    const bool negate = fil_domain.negate();
    auto before = [negate](Real a, Real b) { return negate ? a > b : a < b; };
    // cell indices break only exact endpoint ties
    auto latest_death_first = [&](const Bar& a, const Bar& b) {
        if (a.death != b.death)
            return before(b.death, a.death);
        return std::tie(a.birth_index, a.death_index) < std::tie(b.birth_index, b.death_index);
    };
    auto earliest_birth_first = [&](const Bar& a, const Bar& b) {
        if (a.birth != b.birth)
            return before(a.birth, b.birth);
        return std::tie(a.birth_index, a.death_index) < std::tie(b.birth_index, b.death_index);
    };

    for(dim_type d = 0 ; d <= fil_domain.max_dim(); ++d) {

        if (result_dim != static_cast<dim_type>(-1) and result_dim != d) {
            continue;
        }

        std::unordered_map<Real, std::vector<Bar>> birth_to_image_bars, birth_to_dom_bars, death_to_image_bars, death_to_cod_bars;

        for(auto&& p_image: image_diagrams.get_diagram_in_dimension(d)) {
            birth_to_image_bars[p_image.birth].push_back(p_image);
            death_to_image_bars[p_image.death].push_back(p_image);
        }

        for(auto&& p_domain: domain_diagrams.get_diagram_in_dimension(d)) {
            birth_to_dom_bars[p_domain.birth].push_back(p_domain);
        }

        for(auto&& p_codomain: codomain_diagrams.get_diagram_in_dimension(d)) {
            death_to_cod_bars[p_codomain.death].push_back(p_codomain);
        }

        // Longest first within each group. Compare the endpoints that differ, not the lengths:
        // two different births can give lengths that round to the same Real.
        for(auto& [key, bars] : birth_to_image_bars) { std::sort(bars.begin(), bars.end(), latest_death_first); }
        for(auto& [key, bars] : death_to_image_bars) { std::sort(bars.begin(), bars.end(), earliest_birth_first); }
        for(auto& [key, bars] : birth_to_dom_bars) { std::sort(bars.begin(), bars.end(), latest_death_first); }
        for(auto& [key, bars] : death_to_cod_bars) { std::sort(bars.begin(), bars.end(), earliest_birth_first); }

        MatchingInDimension domain_to_image, image_to_codomain;

        for(auto& [birth, domain_bars]: birth_to_dom_bars) {
            // if there are no image bars with this birth, image_bars will be empty and the for loop will not be executed
            auto& image_bars = birth_to_image_bars[birth];

            for(size_t i = 0 ; i < std::min(domain_bars.size(), image_bars.size()) ; ++i) {
                domain_to_image[domain_bars[i]] = image_bars[i];
            }
        }

        for(auto& [death, image_bars]: death_to_image_bars) {
            auto& codomain_bars = death_to_cod_bars[death];

            for(size_t i = 0 ; i < std::min(image_bars.size(), codomain_bars.size()) ; ++i) {
                image_to_codomain[image_bars[i]] = codomain_bars[i];
            }
        }

        induced_matching[d] = compose_matchings(domain_to_image, image_to_codomain);
    }

    return induced_matching;
}

} // namespace oineus
