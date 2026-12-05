#pragma once

#include <vector>
#include <map>
#include <unordered_map>
#include <iterator>
#include <ostream>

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
        // both filtrations are on the same complex: find each codomain cell in the domain
        // once (by vertex set, so the two may use different encodings of the same cells)
        codomain_to_domain_ = map_sorted_ids(fil_codomain_, fil_domain_, {}, n_threads_);
        for(size_t i = 0; i < codomain_to_domain_.size(); ++i)
            if (codomain_to_domain_[i] < 0)
                throw std::runtime_error("induced matching: the two filtrations must be filtrations of the same complex, but "
                        + describe_cell(fil_codomain_, i) + " of the containing filtration is not in the included one");
    }

    void check_sizes()
    {
        if (fil_domain_.max_dim() != fil_codomain_.max_dim())
            throw std::runtime_error("not supported");

        for(dim_type d = 0 ; d < fil_domain_.max_dim() ; ++d) {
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

    Real domain_negate() const { return fil_domain_.negate(); }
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

template<class Cell, class Real>
Diagrams<Real> get_image_diagram(const VRUDecomposition<typename Cell::Int>& dcmp, InclusionFiltration<Cell, Real>& fil, bool include_inf_points)
{
    using Int = typename Cell::Int;

    if (not dcmp.is_reduced)
        throw std::runtime_error("Cannot compute diagram from non-reduced matrix, call reduce_parallel");

    Diagrams<Real> result = fil.size() == 0 ? Diagrams<Real>() : Diagrams<Real>(fil.max_dim());

    std::unordered_set<size_t> unmatched_positive;

    auto& r_data = dcmp.r_data;

    if (include_inf_points) {
        for(size_t col_idx = 0 ; col_idx < r_data.size() ; ++col_idx) {
            auto col = &r_data[col_idx];

            if (is_zero(col)) {
                unmatched_positive.insert(fil.col_index(col_idx, dcmp.dualize()));
                continue;
            }
        }
    }

    for(size_t col_idx = 0 ; col_idx < r_data.size() ; ++col_idx) {
        auto col = &r_data[col_idx];

        if (is_zero(col))
            continue;

        // finite point
        Int birth_idx = fil.row_index(low(col), dcmp.dualize());
        Int death_idx = fil.col_index(col_idx, dcmp.dualize());

        if (include_inf_points)
            unmatched_positive.erase(birth_idx);

        dim_type dim = fil.dim_by_sorted_id(birth_idx);

        Real birth = fil.row_value(birth_idx);
        Real death = fil.col_value(death_idx);

        bool include_point = birth != death;
        if (include_point) {
            if (dcmp.dualize()) {
                result.add_point(dim - 1, death, birth, death_idx, birth_idx);
            } else {
                result.add_point(dim, birth, death, birth_idx, death_idx);
            }
        }
    }

    if (include_inf_points) {
        for(size_t row_idx: unmatched_positive) {
            // finite point
            Int birth_idx = fil.row_index(row_idx, dcmp.dualize());
            Int death_idx = std::numeric_limits<Int>::max();

            dim_type dim = fil.dim_by_sorted_id(birth_idx);

            Real birth = fil.row_value(birth_idx);
            Real death = std::numeric_limits<Real>::infinity();
            if (fil.domain_negate())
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

    std::vector<Int> old_ids_dom(fil_domain.size()), old_ids_cod(fil_codomain.size());
    std::vector<Real> domain_values(fil_domain.size()), codomain_values(fil_codomain.size());

    for(size_t i = 0 ; i < fil_domain.size() ; ++i) {
        // tau = f(sigma)
        const auto& sigma = fil_domain.cells()[i];
        const auto& tau = fil_codomain.cells()[i];
        old_ids_dom[i] = sigma.get_id();
        old_ids_cod[i] = tau.get_id();
        domain_values[i] = sigma.get_value();
        codomain_values[i] = tau.get_value();
    }

    InclusionFiltration<Cell, Real> ifil(fil_domain, fil_codomain, n_threads);

    bool dualize = false;

    Decomposition dcmp_dom(fil_domain, dualize);
    Decomposition dcmp_cod(fil_codomain, dualize);

    ReductionParams params;
    params.n_threads = n_threads;
    params.use_clearing = true;
    params.compute_v = params.compute_u = false;

    dcmp_dom.reduce(params);
    dcmp_cod.reduce(params);

    Decomposition dcmp_image(ifil.boundary_matrix_full(), fil_domain.size());
    params.use_clearing = false;

    dcmp_image.reduce(params);

    bool include_infinite_points = true;

    auto image_diagrams = get_image_diagram(dcmp_image, ifil, include_infinite_points);
    auto domain_diagrams = dcmp_dom.diagram(fil_domain, include_infinite_points);
    auto codomain_diagrams = dcmp_cod.diagram(fil_codomain, include_infinite_points);

    for(dim_type d = 0 ; d < fil_domain.max_dim(); ++d) {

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

        for(auto& [key, bars] : birth_to_image_bars) { std::sort(bars.begin(), bars.end(), std::greater<Bar>()); }
        for(auto& [key, bars] : death_to_image_bars) { std::sort(bars.begin(), bars.end(), std::greater<Bar>()); }
        for(auto& [key, bars] : birth_to_dom_bars) { std::sort(bars.begin(), bars.end(), std::greater<Bar>()); }
        for(auto& [key, bars] : death_to_cod_bars) { std::sort(bars.begin(), bars.end(), std::greater<Bar>()); }

        MatchingInDimension domain_to_image, image_to_codomain;

        for(auto& [birth, domain_bars]: birth_to_dom_bars) {
            // if there are no image bars with this birth, image_bars will be empty and the for loop will not be executed
            auto& image_bars = birth_to_image_bars[birth];

            // TODO: sort domain_bars, image_bars by persistence
            // for now, assume general position, domain_bars and image_bars have size 1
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
