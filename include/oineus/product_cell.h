#pragma once
#include <utility>
#include <type_traits>
#include <exception>
#include <vector>
#include <string>
#include <sstream>
#include <cassert>

#include "common_defs.h"
#include "simplex.h"
#include "cell_with_value.h"
#include "filtration.h"

namespace oineus {

template<class CellA, class CellB=CellA>
struct ProductCell {
    using Uid = std::pair<typename CellA::Uid, typename CellB::Uid>;
    using Boundary = std::vector<Uid>;
    using Int = typename CellA::Int;
    // products in the codebase are built from self-contained factors (Simplex),
    // so the product is self-contained too.
    using Geometry = NoGeometry;

    static_assert(std::is_integral_v<typename CellA::Int>);

    CellA cell_1_;
    CellB cell_2_;
    Int id_ {0};

    ProductCell() = default;
    ProductCell(const ProductCell&) = default;
    ProductCell(ProductCell&&) = default;
    ProductCell& operator=(const ProductCell&) = default;
    ProductCell& operator=(ProductCell&&) = default;

    ProductCell(const CellA& cell_1, const CellB& cell_2)
            :cell_1_(cell_1), cell_2_(cell_2) { }
    ProductCell(CellA&& cell_1, CellB&& cell_2)
            :cell_1_(cell_1), cell_2_(cell_2) { }

    bool operator==(const ProductCell& other) const { return cell_1_ == other.cell_1_ && cell_2_ == other.cell_2_; }
    bool operator!=(const ProductCell& other) const { return !(*this == other); }

    Uid get_uid() const { return {cell_1_.get_uid(), cell_2_.get_uid()}; }

    Int get_id() const { return id_; }
    void set_id(Int new_id) { id_ = new_id; }
    void set_uid() { cell_1_.set_uid(); cell_2_.set_uid(); }

    dim_type dim() const { return cell_1_.dim() + cell_2_.dim(); }

    CellA get_factor_1() const { return cell_1_; }
    CellB get_factor_2() const { return cell_2_; }

    static std::string uid_to_string(const Uid& uid)
    {
        std::stringstream ss;

        ss << "[uid_1 = " << CellA::uid_to_string(uid.first);
        ss << ", uid_2 = " << CellB::uid_to_string(uid.second) << "]";

        return ss.str();
    }

    std::string uid_as_string() const
    {
        return uid_to_string(get_uid());
    }


    Boundary boundary() const
    {
        Boundary result;

        for(auto b_1: cell_1_.boundary()) {
            result.push_back({b_1, cell_2_.get_uid()});
        }

        for(auto b_2: cell_2_.boundary()) {
            result.push_back({cell_1_.get_uid(), b_2});
        }

        return result;
    }

    std::string repr() const
    {
        std::stringstream ss;
        ss << "ProductCell(factor_1 = " << get_factor_1() << ", factor_2 = " << get_factor_2() << ", id = " << get_id() << ")";
        return ss.str();
    }

    friend std::ostream& operator<<(std::ostream& out, const ProductCell& s)
    {
        out <<  s.get_factor_1() << " x " << s.get_factor_2();
        return out;
    }

    struct UidHasher {
        std::size_t operator()(const ProductCell::Uid& x) const
        {
            std::size_t seed = 0;
            oineus::hash_combine(seed, typename CellA::UidHasher()(x.first));
            oineus::hash_combine(seed, typename CellB::UidHasher()(x.second));
            return seed;
        }
    };

    using UidSet = std::unordered_set<Uid, UidHasher>;
};

template<class CellA, class CellB>
bool has_unencodable_uid(const ProductCell<CellA, CellB>& sigma)
{
    return has_unencodable_uid(sigma.cell_1_) or has_unencodable_uid(sigma.cell_2_);
}

template<class Cell, class Real>
std::vector<size_t> get_inclusion_mapping(const Filtration<Cell, Real>& fil_domain, const Filtration<Cell, Real>& fil_target)
{
    std::vector<size_t> result;
    result.reserve(fil_domain.size());

    for(size_t sigma_idx = 0 ; sigma_idx < fil_domain.size() ; ++sigma_idx) {
        auto image_sigma_idx = fil_target.sorted_id_by_uid_or_neg_(fil_domain.cells()[sigma_idx].get_uid());
        if (image_sigma_idx < 0) {
            throw std::runtime_error("mapping_cylinder: fil_domain is not a subcomplex of fil_codomain: "
                    + describe_cell(fil_domain, sigma_idx) + " of fil_domain is not in fil_codomain");
        }
        result.push_back(static_cast<size_t>(image_sigma_idx));
    }

    return result;
}

// Append product cells (cell, sigma) to `result`. Each product cell
// receives value fil_max(cell.value, sigma_value) under the supplied
// `negate` flag. Pass sigma_value = filtration-order -inf (i.e.
// Filtration::neg_infinity()) to have the product inherit cell.value
// unchanged -- useful for mapping cylinders where the auxiliary vertex
// must not perturb the filtration order.
// AllocIn/AllocOut are deduced so the input (a Filtration's jemalloc-backed
// CellVector) and the output buffer can carry any allocator.
template<class CWV, class AllocIn, class AllocOut>
void append_products(const std::vector<CWV, AllocIn>& cells,
        const Simplex<typename CWV::Int>& sigma,
        typename CWV::Real sigma_value,
        bool negate,
        std::vector<CellWithValue<ProductCell<typename CWV::Cell, Simplex<typename CWV::Int>>, typename CWV::Real>, AllocOut>& result)
{
    CALI_CXX_MARK_FUNCTION;
    using ProdCell = ProductCell<typename CWV::Cell, Simplex<typename CWV::Int>>;
    using Real = typename CWV::Real;

    auto fil_max = [negate](Real a, Real b) { return negate ? std::min(a, b) : std::max(a, b); };

    for(const auto& cell: cells) {
        result.emplace_back(ProdCell(cell.get_cell(), sigma), fil_max(cell.get_value(), sigma_value));
    }
}

template<class Cell, class Real>
Filtration<ProductCell<Cell, Simplex<typename Cell::Int>>, Real>
multiply_filtration(const Filtration<Cell, Real>& fil,
        const Simplex<typename Cell::Int>& sigma,
        Real sigma_value)
{
    CALI_CXX_MARK_FUNCTION;
    using ProdCWV = CellWithValue<ProductCell<Cell, Simplex<typename Cell::Int>>, Real>;

    std::vector<ProdCWV, JeAllocator<ProdCWV>> result_simplices;
    result_simplices.reserve(fil.size());
    append_products(fil.cells(), sigma, sigma_value, fil.negate(), result_simplices);

    return { std::move(result_simplices), fil.negate(), 1, fil.is_subfiltration() };
}

// Convenience overload: sigma value defaults to filtration-order -inf,
// so each product cell inherits the value of its primary factor.
template<class Cell, class Real>
Filtration<ProductCell<Cell, Simplex<typename Cell::Int>>, Real>
multiply_filtration(const Filtration<Cell, Real>& fil, const Simplex<typename Cell::Int>& sigma)
{
    return multiply_filtration(fil, sigma, fil.neg_infinity());
}

template<class Cell, class Real>
Filtration<ProductCell<Cell, Simplex<typename Cell::Int>>, Real>
build_mapping_cylinder(const Filtration<Cell, Real>& fil_domain,
        const Filtration<Cell, Real>& fil_codomain,
        const Simplex<typename Cell::Int>& v_domain,
        const Simplex<typename Cell::Int>& v_codomain,
        Real v_domain_value,
        Real v_codomain_value)
/**
 * @tparam Cell class of cells in filtrations
 * @tparam Real double or float
 * @param fil_domain filtration of space L
 * @param fil_codomain filtration of space K, L \subset K
 * @param v_domain vertex by which cells of fil_domain are multiplied to get the top of the mapping cylinder
 * @param v_codomain vertex by which cells of fil_codomain are multiplied to get the bottom of the mapping cylinder
 * @param v_domain_value filtration value to assign to v_domain. Pass fil_domain.neg_infinity() (the default
 *        in the convenience overload) to keep the cylinder's persistent homology equivalent to the inclusion's.
 * @param v_codomain_value filtration value to assign to v_codomain. Pass fil_codomain.neg_infinity() for the
 *        same reason.
 * @return Filtration of a mapping cylinder of the inclusion L \to K. Type of cells in the returned filtration is Cell \times Simplex.
 */
{
    CALI_CXX_MARK_FUNCTION;
    using Int = typename Cell::Int;
    using ProdCell = ProductCell<Cell, Simplex<Int>>;
    using ResultCell = CellWithValue<ProdCell, Real>;

    if (fil_domain.negate() != fil_codomain.negate()) {
        throw std::runtime_error("different negate values not supported");
    }

    if (v_domain.get_uid() == v_codomain.get_uid()) {
        throw std::runtime_error("cannot use same vertices for top and bottom of the cylinder");
    }

    if (v_domain.dim() != 0 or v_codomain.dim() != 0) {
        throw std::runtime_error("v_domain and v_codomain must be vertices (zero-dimensional simplices)");
    }

    auto f = get_inclusion_mapping<Cell, Real>(fil_domain, fil_codomain);

    Simplex<Int> edge {std::max(v_domain.get_id(), v_codomain.get_id()) + 1, {v_domain.get_vertices()[0], v_codomain.get_vertices()[0]}};
    // Edge spans both auxiliary vertices, so it must enter the filtration no
    // earlier than either endpoint.
    [[maybe_unused]] Real edge_value = fil_domain.fil_max(v_domain_value, v_codomain_value);

    std::vector<ResultCell, JeAllocator<ResultCell>> cyl_simplices;
    cyl_simplices.reserve(2 * fil_domain.size() + fil_codomain.size());

    bool negate = fil_domain.negate();
    // get top simplices
    append_products(fil_domain.cells(), v_domain, v_domain_value, negate, cyl_simplices);
    // get bottom simplices
    append_products(fil_codomain.cells(), v_codomain, v_codomain_value, negate, cyl_simplices);
    // get cylinder interior simplices
    append_products(fil_domain.cells(), edge, edge_value, negate, cyl_simplices);

    const bool is_sub = fil_domain.is_subfiltration() or fil_codomain.is_subfiltration();
    return Filtration<ProdCell, Real>(std::move(cyl_simplices), fil_domain.negate(), 1, is_sub);
}

// Convenience overload: vertex values default to filtration-order -inf,
// matching the historical behavior where the auxiliary vertices' values
// were ignored.
template<class Cell, class Real>
Filtration<ProductCell<Cell, Simplex<typename Cell::Int>>, Real>
build_mapping_cylinder(const Filtration<Cell, Real>& fil_domain,
        const Filtration<Cell, Real>& fil_codomain,
        const Simplex<typename Cell::Int>& v_domain,
        const Simplex<typename Cell::Int>& v_codomain)
{
    return build_mapping_cylinder(fil_domain, fil_codomain, v_domain, v_codomain,
            fil_domain.neg_infinity(), fil_codomain.neg_infinity());
}

template<class Cell, class Real>
std::pair<Filtration<ProductCell<Cell, Simplex<typename Cell::Int>>, Real>, std::vector<typename Cell::Int>>
build_mapping_cylinder_with_indices(const Filtration<Cell, Real>& fil_domain,
        const Filtration<Cell, Real>& fil_codomain,
        const Simplex<typename Cell::Int>& v_domain,
        const Simplex<typename Cell::Int>& v_codomain,
        Real v_domain_value,
        Real v_codomain_value)
/**
 * @tparam Cell class of cells in filtrations
 * @tparam Real double or float
 * @param fil_domain filtration of space L
 * @param fil_codomain filtration of space K, L \subset K
 * @param v_domain vertex by which cells of fil_domain are multiplied to get the top of the mapping cylinder
 * @param v_codomain vertex by which cells of fil_codomain are multiplied to get the bottom of the mapping cylinder
 * @param v_domain_value filtration value of v_domain (use fil_domain.neg_infinity() to keep results equivalent
 *        to the inclusion's persistent homology).
 * @param v_codomain_value filtration value of v_codomain (likewise).
 * @return A pair, first component: filtration of a mapping cylinder of the inclusion L \to K, second component: indices of critical values.
 * Second component: indices of critical values. Type of cells in the returned filtration is Cell \times Simplex. Indices are with respect to concatenated arrays
 * of critical values of fil_domain and fil_codomain (in this order).
 */
{
    CALI_CXX_MARK_FUNCTION;
    using Int = typename Cell::Int;
    using ProdCell = ProductCell<Cell, Simplex<Int>>;
    using ResultCell = CellWithValue<ProdCell, Real>;

    auto fil = build_mapping_cylinder(fil_domain, fil_codomain, v_domain, v_codomain,
            v_domain_value, v_codomain_value);

    [[maybe_unused]] Real edge_value = fil_domain.fil_max(v_domain_value, v_codomain_value);

    std::vector<Int> crit_val_indices;
    crit_val_indices.reserve(fil.size());
    for(const ResultCell& cell : fil.cells()) {
        Int cell_id = cell.get_id();
        if (cell_id < static_cast<Int>(fil_domain.size())) {
            // domain simplex x v_domain, critical value comes from domain
            assert(cell.get_factor_2().get_vertices() == Simplex<Int>::IdxVector({v_domain.get_id()}));
            assert(cell.get_value() == fil_domain.fil_max(fil_domain.get_cell_value(cell_id), v_domain_value));

            crit_val_indices.push_back(cell_id);
        } else if (cell_id < static_cast<Int>(fil_domain.size() + fil_codomain.size())) {
            // codomain simplex x v_codomain, critical value comes from codomain
            // in the concatenated tensor, it's still cell_id
            assert(cell.get_factor_2().get_vertices() == Simplex<Int>::IdxVector({v_codomain.get_id()}));
            assert(cell.get_value() == fil_codomain.fil_max(fil_codomain.get_cell_value(cell_id-fil_domain.size()), v_codomain_value));

            crit_val_indices.push_back(cell_id);
        } else {
            // domain simplex x [v_domain, v_codomain] critical value comes from domain
            assert(cell.get_factor_2().get_vertices() == Simplex<Int>::IdxVector({v_domain.get_id(), v_codomain.get_id()}) or cell.get_factor_2().get_vertices() == Simplex<Int>::IdxVector({v_codomain.get_id(), v_domain.get_id()}) );
            assert(cell_id >= static_cast<Int>(fil_domain.size() + fil_codomain.size()));

            Int domain_id = cell_id - fil_domain.size() - fil_codomain.size();

            assert(cell.get_value() == fil_domain.fil_max(fil_domain.get_cell_value(domain_id), edge_value));

            crit_val_indices.push_back(domain_id);
        }
    }

    return { fil, crit_val_indices };
}

// Convenience overload: vertex values default to filtration-order -inf.
template<class Cell, class Real>
std::pair<Filtration<ProductCell<Cell, Simplex<typename Cell::Int>>, Real>, std::vector<typename Cell::Int>>
build_mapping_cylinder_with_indices(const Filtration<Cell, Real>& fil_domain,
        const Filtration<Cell, Real>& fil_codomain,
        const Simplex<typename Cell::Int>& v_domain,
        const Simplex<typename Cell::Int>& v_codomain)
{
    return build_mapping_cylinder_with_indices(fil_domain, fil_codomain, v_domain, v_codomain,
            fil_domain.neg_infinity(), fil_codomain.neg_infinity());
}

} // end of namespace oineus

namespace std {
    template<class CellA, class CellB>
    struct hash<oineus::ProductCell<CellA, CellB>> {
        std::size_t operator()(const oineus::ProductCell<CellA, CellB>& sigma) const
        {
            std::size_t seed = 0;
            oineus::hash_combine(seed, std::hash<CellA>()(sigma.get_factor_1()));
            oineus::hash_combine(seed, std::hash<CellB>()(sigma.get_factor_2()));
            return seed;
        }
    };
} //end of namespace std
