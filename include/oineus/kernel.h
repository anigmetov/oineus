#pragma once

#include <vector>
#include <unordered_map>
#include <cmath>
#include <numeric>
#include <ostream>

#include "taskflow/taskflow.hpp"
#include "taskflow/algorithm/for_each.hpp"

#include "simplex.h"
#include "sparse_matrix.h"
#include "decomposition.h"
#include "filtration.h"
#include "diagram.h"
#include "profile.h"

// suppress pragma message from boost
#define BOOST_BIND_GLOBAL_PLACEHOLDERS

namespace oineus {

struct KICRParams {
    bool codomain {false}; // compute dcmp_F (diagrams of the ambient filtration) --- redundant for ker-im-cok
    bool kernel {true};
    bool image  {true};
    bool cokernel {true};
    bool include_zero_persistence {false};
    bool verbose {false};
    bool sanity_check {false};
    int n_threads {1};
    ReductionParams params_f;
    ReductionParams params_g;
    ReductionParams params_ker;
    ReductionParams params_im;
    ReductionParams params_cok;
    // check that K and L assign equal values (up to floating-point tolerance) to every shared cell
    bool check_shared_values {true};
    // validate vertex_map up front: injective, and every entry is a vertex of K
    bool check_vertex_map {false};
};

inline std::ostream& operator<<(std::ostream& out, const KICRParams& p)
{
    out << "KICRParams(kernel = " << p.kernel;
    out << ", image = " << p.image;
    out << ", cokernel = " << p.cokernel;
    out << ", codomain = " << p.codomain;
    out << ", include_zero_persistence = " << p.include_zero_persistence;
    out << ", verbose = " << p.verbose;
    out << ", check_shared_values = " << p.check_shared_values;
    out << ", check_vertex_map = " << p.check_vertex_map;
    out << ", n_threads = " << p.n_threads;
    out << ", params_f = " << p.params_f;
    out << ", params_g = " << p.params_g;
    if (p.kernel) out << ", params_ker = " << p.params_ker;
    if (p.image)  out << ", params_im = " << p.params_im;
    if (p.cokernel)  out << ", params_cok = " << p.params_cok;
    out << ")";
    return out;
}

inline bool operator==(const KICRParams& a, const KICRParams& b)
{
    return a.codomain == b.codomain
        && a.kernel == b.kernel
        && a.image == b.image
        && a.cokernel == b.cokernel
        && a.include_zero_persistence == b.include_zero_persistence
        && a.verbose == b.verbose
        && a.sanity_check == b.sanity_check
        && a.check_shared_values == b.check_shared_values
        && a.check_vertex_map == b.check_vertex_map
        && a.n_threads == b.n_threads
        && a.params_f == b.params_f
        && a.params_g == b.params_g
        && a.params_ker == b.params_ker
        && a.params_im == b.params_im
        && a.params_cok == b.params_cok;
}

inline bool operator!=(const KICRParams& a, const KICRParams& b)
{
    return !(a == b);
}

template<typename Cell, typename Real_, int P = 2>
struct KerImCokReduced {
    using Int = typename Cell::Int;
    using Real = Real_;
    using MatrixTraits = SimpleSparseMatrixTraits<Int, P>;
    using Column = typename MatrixTraits::Column;
    using Matrix = typename MatrixTraits::Matrix;
    using Fil = Filtration<Cell, Real>;

    using VRUDecomp = VRUDecomposition<Int>;
    using Point = DgmPoint<Real>;
    using Dgms = oineus::Diagrams<Real>;

public:
    Fil fil_K_;          //Full complex with the function values for F
    Fil fil_L_;          //Sub complex with the function values for G
    VRUDecomp dcmp_F_;   //the reduced triple for F0
    typename VRUDecomp::MatrixData dcmp_F_D_;   //the reduced triple for F0
    VRUDecomp dcmp_G_;   //reduced triple for G
    VRUDecomp dcmp_im_;  //reduced image triple
    VRUDecomp dcmp_ker_; //reduced kernel triple
    VRUDecomp dcmp_cok_; //reduced cokernel triple
    int max_dim_ {-1};   //the maximum dimension of a cell (-1 so the defaulted ctor, used by pickle __setstate__, leaves a valid value rather than an indeterminate int)
    Dgms dom_diagrams_;  // diagrams of the included complex L
    Dgms cod_diagrams_;  // diagrams of the ambient complex K
    Dgms ker_diagrams_;  // kernel diagrams (essentially, map dim -> vector of DgmPoints)
    Dgms im_diagrams_;   // image diagrams
    Dgms cok_diagrams_;  // cokernel diagrams
// private:
    std::vector<size_t> sorted_K_to_sorted_L_; // given sorted_id i of cell in K, sorted_K_to_sorted_L_[i] is its sorted_id in L; for cells not in K, stores k_invalid_index
    std::vector<size_t> sorted_L_to_sorted_K_; // given sorted_id i of cell in L, sorted_L_to_sorted_K_[i] is its sorted_id in K
    std::vector<size_t> new_order_to_old_;     // given sorted_id i of cell in K, new_order_to_old[i] is its index in the ordering 'first L, then K-L', used in D_im
    std::vector<size_t> old_order_to_new_;     // the inverse of the above
    std::vector<size_t> K_to_ker_column_index_;
    KICRParams params_;

    // entries (rows) in col are indexed w.r.t. K filtration order
    // return col reindexed by the new order: L first, K-L second
    // TODO: add to MatrixTraits
    Column reindex_to_new_order(const Column& col) const
    {
        Column new_col = col;

        for(auto& x: new_col)
            x = old_order_to_new_[x];

        MatrixTraits::sort(new_col);

        return new_col;
    }

    Matrix compute_d_im() const
    {
        CALI_CXX_MARK_FUNCTION;
        const Matrix& m = dcmp_F_D_;

        Matrix result;

        result.reserve(m.size());

        for(const auto& col: m) {
            result.emplace_back(reindex_to_new_order(col));
        }

        return result;
    }

    // take columns from v that correspond to cycles (i.e., the corresponding column in r is zero)
    // apply old_to_new_order to them (reorder rows)
    // return the matrix comprised of the resulting columns
    Matrix compute_d_ker()
    {
        CALI_CXX_MARK_FUNCTION;
        const Matrix& v = dcmp_im_.get_V();
        const Matrix& r = dcmp_im_.get_R();

        Matrix result;

        size_t result_col_idx {0}, n_cycles {0}, n_non_cycles {0};

        if (params_.params_ker.n_threads > 1) {
            // can do with prefix sum, but this should be fast enough to keep serial
            for(size_t col_idx = 0 ; col_idx < v.size() ; ++col_idx) {
                if (is_zero(r[col_idx])) {
                    n_cycles++;
                    K_to_ker_column_index_[col_idx] = result_col_idx;
                    result_col_idx++;
                }
            }

            n_non_cycles = v.size() - n_cycles;

            tf::Executor executor(params_.params_ker.n_threads);
            tf::Taskflow taskflow_d_ker;

            result = Matrix(n_cycles, Column());

            taskflow_d_ker.for_each_index((size_t)0, v.size(), (size_t)1,
                    [this, &v, &result](size_t col_idx) {
                        size_t result_idx = K_to_ker_column_index_[col_idx];
                        if (result_idx != k_invalid_index)
                            result[K_to_ker_column_index_[col_idx]] = reindex_to_new_order(v[col_idx]);
                    });

            executor.run(taskflow_d_ker).get();
        } else {
            for(size_t col_idx = 0 ; col_idx < v.size() ; ++col_idx) {
                if (not is_zero(r[col_idx])) {
                    n_non_cycles++;
                    continue;
                }

                n_cycles++;

                result.emplace_back(reindex_to_new_order(v[col_idx]));

                K_to_ker_column_index_[col_idx] = result_col_idx;

                result_col_idx++;
            }
        }
        if (params_.verbose) std::cerr << "compute_d_ker: n_non_cycles = " << n_non_cycles << ", n_cycles = " << n_cycles << std::endl;
        return result;
    }

    Matrix compute_d_cok()
    {
        CALI_CXX_MARK_FUNCTION;
        Matrix d_cok = dcmp_F_D_;

        for(size_t i = 0 ; i < d_cok.size() ; i++) {
            auto index_in_L = sorted_K_to_sorted_L_[i];
            // skip non-L columns
            if (index_in_L == k_invalid_index)
                continue;

            // if the column in V for L is not a cycle, skip
            if (not is_zero(dcmp_G_.get_R()[index_in_L]))
                continue;

            // copy column of V_g to a new column
            Column new_col = dcmp_G_.get_V()[index_in_L];

            // indexing in G is with respect to L simplices, must re-index w.r.t. K
            for(auto& x: new_col)
                x = sorted_L_to_sorted_K_[x];

            // sorting not needed: new_col was sorted before
            d_cok[i] = std::move(new_col);
        }

        return d_cok;
    }

public:

    bool is_in_L(size_t index_in_K) const
    {
        return sorted_K_to_sorted_L_[index_in_K] != k_invalid_index;
    }

    bool is_in_K_only(size_t index_in_K) const
    {
        return sorted_K_to_sorted_L_[index_in_K] == k_invalid_index;
    }

    bool operator==(const KerImCokReduced& other) const
    {
        return fil_K_ == other.fil_K_
            && fil_L_ == other.fil_L_
            && dcmp_F_ == other.dcmp_F_
            && dcmp_F_D_ == other.dcmp_F_D_
            && dcmp_G_ == other.dcmp_G_
            && dcmp_im_ == other.dcmp_im_
            && dcmp_ker_ == other.dcmp_ker_
            && dcmp_cok_ == other.dcmp_cok_
            && max_dim_ == other.max_dim_
            && dom_diagrams_ == other.dom_diagrams_
            && cod_diagrams_ == other.cod_diagrams_
            && ker_diagrams_ == other.ker_diagrams_
            && im_diagrams_ == other.im_diagrams_
            && cok_diagrams_ == other.cok_diagrams_
            && sorted_K_to_sorted_L_ == other.sorted_K_to_sorted_L_
            && sorted_L_to_sorted_K_ == other.sorted_L_to_sorted_K_
            && new_order_to_old_ == other.new_order_to_old_
            && old_order_to_new_ == other.old_order_to_new_
            && K_to_ker_column_index_ == other.K_to_ker_column_index_
            && params_ == other.params_;
    }

    bool operator!=(const KerImCokReduced& other) const
    {
        return !(*this == other);
    }

    // Default ctor: leaves everything empty, does NOT reduce. The reducing ctor
    // below suppresses the implicit default, so declare it explicitly -- pickle's
    // __setstate__ uses it to fill fields directly instead of re-running the
    // expensive kernel/image/cokernel reduction only to overwrite the result.
    KerImCokReduced() = default;

    // parameters: complex K, a subcomplex L, reduction params. vertex_map relabels L's
    // vertices: L's vertex v is K's vertex vertex_map[v]; empty means the identity. L is
    // taken by value: the reduction keeps its own copy anyway, so a caller that converted L
    // to K's cell type (convert_filtration) moves the converted copy in.
    KerImCokReduced(const Fil& K, Fil L,
                    KICRParams& params,
                    const std::vector<Int>& vertex_map = {},
                    bool already_relabelled = false)
            :
            fil_K_(K),
            fil_L_(std::move(L)),
            max_dim_(K.size() == 0 ? -1 : static_cast<int>(K.max_dim())),
            ker_diagrams_(K.size() == 0 ? Dgms() : Dgms(K.max_dim())),
            im_diagrams_(K.size() == 0 ? Dgms() : Dgms(K.max_dim())),
            cok_diagrams_(K.size() == 0 ? Dgms() : Dgms(K.max_dim())),
            sorted_K_to_sorted_L_(K.size(), k_invalid_index),
            sorted_L_to_sorted_K_(fil_L_.size(), k_invalid_index),
            new_order_to_old_(K.size(), k_invalid_index),
            old_order_to_new_(K.size(), k_invalid_index),
            K_to_ker_column_index_(K.size(), k_invalid_index),
            params_(params)
    {
        if (params_.verbose) { std::cerr << "Performing kernel, image, cokernel reduction, reduction parameters: " << params << std::endl; }

        // rough counting check, also in Release mode
        if (fil_K_.size() < fil_L_.size())
            throw std::runtime_error("second argument L must be a subcomplex of the first argument K");

        if (fil_K_.negate() != fil_L_.negate())
            throw std::runtime_error("Ker-Im-Cok: K and L must have the same negate (filtration direction)");

        if (params_.check_vertex_map)
            check_vertex_map(vertex_map, fil_K_);

        if (params_.n_threads > 1) {
            // propagate the top-level thread count only into nested params the user
            // left at the default, so an explicit per-stage n_threads survives
            const int default_n_threads = ReductionParams{}.n_threads;
            for(ReductionParams* p: {&params_.params_f, &params_.params_g, &params_.params_ker, &params_.params_im, &params_.params_cok})
                if (p->n_threads == default_n_threads)
                    p->n_threads = params_.n_threads;
        }

        // Match L's cells in K by vertex set: raw uids when K and L share a geometry and no
        // vertex_map is given, re-encoding otherwise (e.g. bit-packed L and K with different
        // field widths pack the same vertex ids differently).
        CALI_MARK_BEGIN("sorted_L_to_sorted_K");
        std::vector<Int> L_in_K = map_sorted_ids(fil_L_, fil_K_, vertex_map, params_.n_threads);
        CALI_MARK_END("sorted_L_to_sorted_K");

        auto shared_values_agree = [](Real a, Real b) {
            if (a == b)
                return true;
            if (not std::isfinite(a) or not std::isfinite(b))
                return false;
            constexpr Real rtol = sizeof(Real) <= 4 ? Real(1e-5) : Real(1e-11);
            constexpr Real atol = sizeof(Real) <= 4 ? Real(1e-6) : Real(1e-12);
            return std::abs(a - b) <= atol + rtol * std::max(std::abs(a), std::abs(b));
        };

        for(size_t i = 0 ; i < fil_L_.size() ; i++) {
            if (L_in_K[i] < 0)
                throw std::runtime_error("Ker-Im-Cok: L is not a subcomplex of K: " + describe_cell(fil_L_, i)
                        + " of L is not in K. "
                        + ((vertex_map.empty() and not already_relabelled)
                                ? "L's vertex v must be K's vertex v (pass vertex_map otherwise), "
                                : "Check vertex_map (L's vertex v is K's vertex vertex_map[v]), ")
                        + "and L must really be a subcomplex: e.g. the alpha complex of A is not a subcomplex of "
                          "the alpha complex of A + B");
            const size_t k = static_cast<size_t>(L_in_K[i]);
            // distinct cells of L have distinct vertex sets, so they can only share a cell of K
            // if vertex_map merges vertices; sorted_K_to_sorted_L_ marks the cells seen so far
            // and is filled for real below, after the optional re-sort
            if (sorted_K_to_sorted_L_[k] != k_invalid_index)
                throw std::invalid_argument("Ker-Im-Cok: two cells of L map to the same cell of K; vertex_map is not injective");
            sorted_K_to_sorted_L_[k] = i;
            const Real val_K = fil_K_.get_cell_value(k);
            const Real val_L = fil_L_.get_cell_value(i);
            if (params_.check_shared_values and not shared_values_agree(val_K, val_L)) {
                std::stringstream ss;
                ss.precision(std::numeric_limits<Real>::max_digits10);
                ss << "Ker-Im-Cok: K and L assign different values to " << describe_cell(fil_L_, i) << " of L ("
                   << val_K << " in K, " << val_L
                   << " in L); L's values must be K's values restricted to L";
                throw std::runtime_error(ss.str());
            }
            // Sync L's private copy to K's exact value so last-ulp noise never desynchronizes
            // domain diagrams from image/kernel/cokernel diagrams or breaks monotonicity on re-sort.
            fil_L_.cells()[i].set_value(val_K);
        }

        // The algorithm needs L's order to be K's order restricted to L, ties included: it
        // combines L's reduction (in L's order) with K's (where L's cells sit in K's order).
        // Independently built filtrations agree, but a vertex_map that permutes vertices, last-ulp
        // noise, or a hand-built L can order tied cells differently, which silently gives wrong
        // diagrams. fil_L_ is our own copy and now carries K's exact values, so putting it in K's
        // order always yields a valid filtration order of L.
        if (std::adjacent_find(L_in_K.begin(), L_in_K.end(), std::greater_equal<Int>()) != L_in_K.end()) {
            std::vector<size_t> new_to_old(fil_L_.size());
            std::iota(new_to_old.begin(), new_to_old.end(), 0);
            std::sort(new_to_old.begin(), new_to_old.end(),
                    [&L_in_K](size_t a, size_t b) { return L_in_K[a] < L_in_K[b]; });
            if (params_.verbose) std::cerr << "re-sorting the copy of L into K's order" << std::endl;
            fil_L_.permute_cells(new_to_old);
            std::vector<Int> sorted_L_in_K(L_in_K.size());
            for(size_t s = 0; s < new_to_old.size(); ++s)
                sorted_L_in_K[s] = L_in_K[new_to_old[s]];
            L_in_K = std::move(sorted_L_in_K);
        }

        CALI_MARK_BEGIN("sorted_K_to_sorted_L");
        for(size_t i = 0 ; i < fil_L_.size() ; i++) {
            const size_t k = static_cast<size_t>(L_in_K[i]);
            sorted_L_to_sorted_K_[i] = k;
            sorted_K_to_sorted_L_[k] = i;
        }
        CALI_MARK_END("sorted_K_to_sorted_L");

        if (params_.verbose) { std::cerr << "K_to_L and L_to_K computed" << std::endl; }

        CALI_MARK_BEGIN("fil_K_.boundary_matrix");
        dcmp_F_D_ = fil_K_.boundary_matrix(params_.n_threads);
        CALI_MARK_END("fil_K_.boundary_matrix");

        //set up the reduction for F  on K
        if (params.codomain) {
            CALI_MARK_BEGIN("dcmp_F.reduce");
            dcmp_F_ = VRUDecomp(dcmp_F_D_);
            dcmp_F_.reduce(params_.params_f);
            if (params_.verbose) { std::cerr << "dcmp_F_ reduced with params = " << params_.params_f << std::endl; }
            CALI_MARK_END("dcmp_F.reduce");
        }

        if (params_.verbose) std::cerr << "starting dcmpG" << std::endl;

        //set up reduction for G on L
        CALI_MARK_BEGIN("dcmp_G.reduce");
        params_.params_g.compute_v = params_.params_g.compute_v or params_.cokernel;
        dcmp_G_ = VRUDecomp(fil_L_.boundary_matrix(params_.n_threads));
        dcmp_G_.reduce(params_.params_g);
        if (params_.verbose) { std::cerr << "dcmp_G_ reduced with params = " << params_.params_g << std::endl; }
        CALI_MARK_END("dcmp_G.reduce");

        if (params.codomain) {
            if (params_.verbose) std::cerr << "starting dcmp_F diagram" << std::endl;
            CALI_MARK_BEGIN("dcmp_F.diagram");
            cod_diagrams_ = dcmp_F_.diagram(fil_K_, true);
            if (params_.verbose) { std::cerr << "cod_diagrams computed" << std::endl; }
            CALI_MARK_END("dcmp_F.diagram");
        }

        CALI_MARK_BEGIN("dcmp_G.diagram");
        dom_diagrams_ = dcmp_G_.diagram(fil_L_, true);
        if (params_.verbose) { std::cerr << "dom_diagrams computed" << std::endl; }
        CALI_MARK_END("dcmp_G.diagram");

        CALI_MARK_BEGIN("new_order_to_old");
        std::iota(new_order_to_old_.begin(), new_order_to_old_.end(), 0);

        if (params_.verbose) std::cerr << "Sorting so that cells in L come before cells in K." << std::endl;

        std::sort(new_order_to_old_.begin(), new_order_to_old_.end(),
                [&](size_t i, size_t j) {
                  if (is_in_L(i) and not is_in_L(j))
                      return true;
                  if (is_in_L(j) and not is_in_L(i))
                      return false;
                  // if both i and j are in L or both are not, use the existing order
                  return i < j;
                });
        CALI_MARK_END("new_order_to_old");

        // map from old order to new order so that we know which cells correspond to which rows.
        // This could be done by just shuffling the row indices, but as we create a new reduction isntance, we need to create a new matrix anyway.

        for(size_t i = 0 ; i < fil_K_.size(); i++) {
            old_order_to_new_[new_order_to_old_[i]] = i;
        }

        if (params_.verbose) std::cerr << "starting dcmp_im" << std::endl;
        // step 2 of the algorithm
        CALI_MARK_BEGIN("dcmp_im");
        // TODO: add clearing here; requires more refined L-before-K order (partitioned by dimension)
        params_.params_im.use_clearing = false;
        // if user wants to compute v, keep it, but if we need ker, we must compute it anyway
        params_.params_im.compute_v = params_.params_im.compute_v or params_.kernel;
        auto d_im = compute_d_im();
        dcmp_im_ = VRUDecomp(d_im);
        dcmp_im_.reduce(params_.params_im);
        if (params_.verbose) { std::cerr << "dcmp_im_ reduced, size=" << dcmp_im_.size() << ", params = " << params_.params_im << std::endl; }
        CALI_MARK_END("dcmp_im");

        // step 3 of the algorithm

        if (params_.verbose) std::cerr << "starting dcmp_ker" << std::endl;
        if (params_.kernel) {
            CALI_MARK_BEGIN("dcmp_ker");
            params_.params_ker.use_clearing = false;
            Matrix d_ker = compute_d_ker();
            // NB: d_ker is not a square matrix, has fewer columns that rows. We must give the number of rows (#cells in K) to VRUDecomp ctor.
            dcmp_ker_ = VRUDecomp(d_ker, fil_K_.size());
            dcmp_ker_.reduce(params_.params_ker);
            if (params_.verbose) { std::cerr << "dcmp_ker reduced, size=" << dcmp_ker_.size() << ", params = " << params_.params_ker << std::endl; }
            CALI_MARK_END("dcmp_ker");
        }

        if (params_.cokernel) {
            // step 4 of the algorithm
            if (params_.verbose) std::cerr << "starting dcmp_cok" << std::endl;
            CALI_MARK_BEGIN("dcmp_cok");
            params_.params_cok.use_clearing = false;
            Matrix d_cok = compute_d_cok();
            // NB: d_cok is not a square matrix, has fewer columns that rows. We must give the number of rows to VRUDecomp ctor.
            dcmp_cok_ = VRUDecomp(d_cok, fil_K_.size());
            dcmp_cok_.reduce(params_.params_cok);
            if (params_.verbose) { std::cerr << "dcmp_cok reduced, size=" << dcmp_cok_.size() << std::endl; }
            CALI_MARK_END("dcmp_cok");
        }

        if (params_.sanity_check) {
            if (params_.verbose) std::cerr << "starting sanity check..." << std::endl;
            sanity_check();
            if (params_.verbose) std::cerr << "sanity check OK" << std::endl;
        }


        if (params_.verbose) std::cerr << "starting kic diagrams" << std::endl;

        if (params_.kernel) generate_ker_diagrams();
        if (params_.cokernel) generate_cok_diagrams();
        if (params_.image) generate_im_diagrams();
    }

    void sanity_check()
    {
        const auto& R_g = dcmp_G_.get_R();
        const auto& R_f = dcmp_F_.get_R();
        const auto& R_im = dcmp_im_.get_R();
        const auto& R_ker = dcmp_ker_.get_R();

        if (params_.codomain and params_.kernel) {
            for(size_t r_g_idx = 0; r_g_idx < R_g.size(); ++r_g_idx) {
                if (is_zero(R_g.at(r_g_idx))) {
                    auto r_f_idx = sorted_L_to_sorted_K_.at(r_g_idx);
                    if (not is_zero(R_f.at(r_f_idx))) {
                        std::cerr << "r_f_idx = " << r_f_idx << ", r_g_idx = " << r_g_idx << std::endl;
                        throw std::runtime_error("condition R_g.at(i) = 0 -> R_f.at(i) =  0 violated");
                    }
                }
            }
        }
        if (params_.verbose) std::cerr << "condition (i) ok" << std::endl;

        if (params_.codomain) {
            for(size_t r_f_idx = 0; r_f_idx < R_f.size(); ++r_f_idx) {
                if (is_zero(R_f.at(r_f_idx)) and not is_zero(R_im.at(r_f_idx))) {
                    std::cerr << "r_f_idx = " << r_f_idx << std::endl;
                    throw std::runtime_error("condition R_f.at(i) = 0 <-> R_f.at(i) =  0 violated: zero in R_f, not zero in R_im");
                }
                if (not is_zero(R_f.at(r_f_idx)) and is_zero(R_im.at(r_f_idx))) {
                    std::cerr << "r_f_idx = " << r_f_idx << std::endl;
                    throw std::runtime_error("condition R_f.at(i) = 0 <-> R_f.at(i) =  0 violated: not zero in R_f, zero in R_im");
                }
            }
        }
        if (params_.verbose) std::cerr << "condition (ii) ok" << std::endl;

        if (params_.kernel) {
            for(size_t r_ker_idx = 0; r_ker_idx < R_ker.size(); ++r_ker_idx) {
                if (is_zero(R_ker.at(r_ker_idx))) {
                    std::cerr << r_ker_idx << std::endl;
                    throw std::runtime_error("zero column in R_ker");
                }
            }
        }

        if (params_.verbose) std::cerr << "condition (iv) ok" << std::endl;

        if (params_.codomain) {
            for(size_t sigma_L_idx = 0; sigma_L_idx < fil_L_.size(); ++sigma_L_idx) {
                size_t index_in_K = sorted_L_to_sorted_K_[sigma_L_idx];

                if (not is_zero(R_f[index_in_K])) {
                    size_t low_in_im = low(R_im[index_in_K]);
                    if (low_in_im >= fil_L_.size()) {
//                        IC(sigma_L_idx, index_in_K, low_in_im);
                        throw std::runtime_error("condition (iii) violated, lowest one in R_im[i] not in L");
                    }
                }

                // (vi) reads R_ker, which exists only when the kernel was computed
                if (params_.kernel and not is_zero(R_g[sigma_L_idx]) and is_zero(R_f[index_in_K])) {
                    size_t low_ker = low(R_ker[K_to_ker_column_index_.at(index_in_K)]);
                    if (low_ker < fil_L_.size()) {
//                        IC(sigma_L_idx, index_in_K, low_ker, fil_L_.size(), fil_K_.size());
                        throw std::runtime_error("condition (vi) violated, lowest one in R_ker[i] is not in K-L");
                    }
                }
            }
        }
        if (params_.verbose) std::cerr << "conditions (iii), (vi) ok" << std::endl;

        if (params_.kernel) {
            for(size_t sigma_K_idx = 0; sigma_K_idx < fil_K_.size(); ++sigma_K_idx) {
                if (is_in_L(sigma_K_idx))
                    continue;

                size_t r_ker_idx = K_to_ker_column_index_.at(sigma_K_idx);
                if (r_ker_idx == k_invalid_index)
                    continue;

                size_t low_ker = low(R_ker.at(r_ker_idx));
                if (low_ker != old_order_to_new_.at(sigma_K_idx)) {
//                    IC(sigma_K_idx, old_order_to_new_[sigma_K_idx], low_ker);
                    throw std::runtime_error("condition (v) violated, lowest one in R_ker[i] is not sigma_i");
                }
            }
        }
        if (params_.verbose) std::cerr << "condition (v) ok" << std::endl;
    }

    void generate_ker_diagrams(bool inf_points = true)
    {
        CALI_CXX_MARK_FUNCTION;
        if (params_.verbose) std::cerr << "generating kernel diagrams" << std::endl;
        // if we need points at infinity,
        // we have to keep track of the matched positive cells;
        // all unmatched kernel birth cells will give a point at infinity
        std::unordered_set<size_t> matched_positive_cells;

        // simplex tau gives death in Ker(g -> f ) iff τ ∈ L,
        // τ is negative in R_g , and τ is positive in R_f
        for(size_t tau_idx = 0 ; tau_idx < dcmp_G_.get_R().size() ; ++tau_idx) {
            // tau is positive -> skip it
            if (dcmp_G_.is_positive(tau_idx)) {
//                if (params_.verbose) std::cerr << "tau_idx not in ker: positive in G" << std::endl;
                continue;
            }

            // always use indices in K in the diagram; tau_idx is w.r.t. L
            size_t death_idx = sorted_L_to_sorted_K_[tau_idx];

            // tau is not positive in R_f -> skip it
            if (dcmp_im_.is_negative(death_idx)) {
                continue;
            }

            // In this case, the lowest one in the column of τ in R_ker
            // corresponds to a simplex σ ∈ K − L that gives birth in Ker(g -> f).
            //Then (σ, τ ) is a pair.

            size_t tau_in_ker_idx = K_to_ker_column_index_.at(death_idx);
            if (tau_in_ker_idx == k_invalid_index) {
                continue;
            }
            size_t sigma_in_ker_idx = low(dcmp_ker_.get_R()[tau_in_ker_idx]);
            size_t birth_idx = new_order_to_old_.at(sigma_in_ker_idx);

            Real birth = fil_K_.value_by_sorted_id(birth_idx);
            Real death = fil_K_.value_by_sorted_id(death_idx);

            dim_type dim = fil_K_.get_cell(death_idx).dim() - 1;

            if (birth != death or params_.include_zero_persistence)
                ker_diagrams_.add_point(dim, birth, death, birth_idx, death_idx, fil_K_.get_id_by_sorted_id(birth_idx), fil_K_.get_id_by_sorted_id(death_idx));

            if (inf_points) {
                assert(matched_positive_cells.count(birth_idx) == 0);
                matched_positive_cells.insert(birth_idx);
            }

            // for kernel p-diagram, birth and death simplices are
            // (p+1)-simplices
            assert(fil_K_.get_cell(death_idx).dim() == fil_K_.get_cell(birth_idx).dim());
        }

        if (params_.verbose) std::cerr << "finite points in kernel diagram generated, found " << matched_positive_cells.size() << std::endl;

        if (inf_points) {
            for(size_t birth_idx = 0 ; birth_idx < dcmp_im_.get_R().size() ; ++birth_idx) {
                // sigma is in L, skip it
                if (is_in_L(birth_idx))
                    continue;

                // sigma is paired
                if (matched_positive_cells.count(birth_idx))
                    continue;

                // sigma is positive in R_f, skip it
                if (dcmp_im_.is_positive(birth_idx))
                    continue;

                size_t low_idx = low(dcmp_im_.get_R()[birth_idx]);

                // lowest one if R_im is in K, not in L
                // order of rows in R_im: L first, then K-L
                if (low_idx >= fil_L_.size())
                    continue;

                Real birth = fil_K_.get_cell_value(birth_idx);

                dim_type dim = fil_K_.get_cell(birth_idx).dim() - 1;
                ker_diagrams_.add_point(dim, birth, fil_K_.infinity(), birth_idx, k_invalid_index, fil_K_.get_id_by_sorted_id(birth_idx), k_invalid_index);
            }
        }

//        if (params_.verbose) {
//            std::cerr << "The kernel diagrams are: " << std::endl;
//            for(int i = 0 ; i <= max_dim_ ; i++) {
//                std::cerr << "Diagram in dimension " << i << " is: [" << std::endl;
//                for(int j = 0 ; j < ker_diagrams_[i].size() ; j++) {
//                    std::cerr << ker_diagrams_[i][j] << std::endl;
//                }
//                std::cerr << "]";
//            }
//        }
    }

    void generate_cok_diagrams(bool inf_points = true)
    {
        CALI_CXX_MARK_FUNCTION;
        if (params_.verbose) std::cerr << "generating cokernel diagrams" << std::endl;
        // if we need points at infinity,
        // we have to keep track of the matched positive cells;
        // all unmatched kernel birth cells will give a point at infinity
        std::unordered_set<size_t> matched_positive_cells;

        const auto& R_im = dcmp_im_.get_R();
        const auto& R_cok = dcmp_cok_.get_R();

        // simplex τ gives death in Cok(g -> f) iff τ is
        // negative in R_f and the lowest one in its column in R_im
        // corresponds to a simplex in K − L
        for(size_t death_idx = 0 ; death_idx < R_im.size() ; ++death_idx) {
            // tau is positive -> skip it
            if (dcmp_im_.is_positive(death_idx)) {
                continue;
            }

            auto im_low = low(R_im.at(death_idx));

            // lowest one in the column of tau in R_im is in L, skip it
            if (im_low < static_cast<Int>(fil_L_.size())) {
                continue;
            }

            // In this case, the lowest one in the column of τ in R_cok corresponds to a
            // simplex σ that gives birth in Cok(g -> f). Then (σ, τ) is a pair.
            // row and column order in R_cok, D_cok is the same as in K
            if (is_zero(R_cok.at(death_idx)))
                continue;
            auto birth_idx = low(R_cok[death_idx]);

            Real birth = fil_K_.value_by_sorted_id(birth_idx);
            Real death = fil_K_.value_by_sorted_id(death_idx);

            dim_type dim = fil_K_.get_cell(birth_idx).dim();

            if (birth != death or params_.include_zero_persistence)
                cok_diagrams_.add_point(dim, birth, death, birth_idx, death_idx, fil_K_.get_id_by_sorted_id(birth_idx), fil_K_.get_id_by_sorted_id(death_idx));

            if (inf_points) {
                assert(matched_positive_cells.count(birth_idx) == 0);
                matched_positive_cells.insert(birth_idx);
            }

            // for cokernel p-diagram, birth is at p-simplex, death is at (p+1)-simplex
            assert(fil_K_.get_cell(death_idx).dim() == dim + 1);
        }

        if (params_.verbose) std::cerr << "cokernel diagrams, finite points done, # matched " << matched_positive_cells.size() << std::endl;

        if (inf_points) {
            // A simplex σ gives birth in Cok(g -> f) iff σ is positive
            // in R_f (eqv.: R_im) and it is either in K − L or negative in R_g .
            for(size_t birth_idx = 0 ; birth_idx < R_im.size() ; ++birth_idx) {
                // sigma is paired, skip it
                if (matched_positive_cells.count(birth_idx)) {
                    continue;
                }

                // sigma is negative in R_im, skip it
                if (dcmp_im_.is_negative(birth_idx)) {
                    continue;
                }

                if (not is_in_K_only(birth_idx)) {
                    // sigma is in K and in L, and sigma is positive in R_g, skip it
                    if (dcmp_G_.is_positive(sorted_K_to_sorted_L_.at(birth_idx)))
                        continue;
                }

                Real birth = fil_K_.value_by_sorted_id(birth_idx);
                dim_type dim = fil_K_.get_cell(birth_idx).dim();
                // K.infinity() will return +inf or -inf depending on
                // negate; plus_inf is max of size_t
                cok_diagrams_.add_point(dim, birth, fil_K_.infinity(), birth_idx, plus_inf, fil_K_.get_id_by_sorted_id(birth_idx), plus_inf);
            }
        }
    }

    // TODO: merge with cokernel diagrams? the logic is close, instead of continue we can just have an if-statement
    void generate_im_diagrams(bool inf_points = true)
    {
        CALI_CXX_MARK_FUNCTION;
        std::unordered_set<size_t> matched_positive_cells;

        const auto& R_im = dcmp_im_.get_R();

        // Death. A simplex τ gives death in Im(g →f ) iff τ is negative in Rf
        // and the lowest one in its column in R_im corresponds to a simplex σ ∈ L.
        // Then (σ, τ ) is a pair.
        for(size_t death_idx = 0 ; death_idx < R_im.size() ; ++death_idx) {
            // tau is positive in R_f -> skip it
            if (dcmp_im_.is_positive(death_idx))
                continue;

            auto im_low = low(R_im.at(death_idx));

            // lowest one in the column of tau in R_im is not in L, skip it
            if (im_low >= static_cast<Int>(fil_L_.size()))
                continue;

            auto birth_idx = new_order_to_old_.at(im_low);

            if (birth_idx == k_invalid_index)
                throw std::runtime_error("indexing error in generate_im_diagrams");

            Real birth = fil_K_.value_by_sorted_id(birth_idx);
            Real death = fil_K_.value_by_sorted_id(death_idx);
            dim_type dim = fil_K_.get_cell(birth_idx).dim();

            if (birth != death or params_.include_zero_persistence)
                im_diagrams_.add_point(dim, birth, death, birth_idx, death_idx, fil_K_.get_id_by_sorted_id(birth_idx), fil_K_.get_id_by_sorted_id(death_idx));

            if (inf_points) {
                assert(matched_positive_cells.count(birth_idx) == 0);
                matched_positive_cells.insert(birth_idx);
            }

            // for image p-diagram, birth is at p-simplex, death is at (p+1)-simplex
            assert(fil_K_.get_cell(death_idx).dim() == dim + 1);
        }

        if (params_.verbose) std::cerr << "image diagrams, finite points done, # matched " << matched_positive_cells.size() << std::endl;

        if (inf_points) {
            int n_inf_points = 0;
            //Birth. A simplex σ gives birth in Im(g →f ) iff σ ∈ L and σ is positive in Rg .
            for(size_t sigma_L_idx = 0 ; sigma_L_idx < dcmp_G_.get_R().size() ; ++sigma_L_idx) {
                size_t birth_idx = sorted_L_to_sorted_K_.at(sigma_L_idx);
                // sigma is paired, skip it
                if (matched_positive_cells.count(birth_idx))
                    continue;

                // sigma is negative in R_g, skip it
                if (dcmp_G_.is_negative(sigma_L_idx))
                    continue;

                Real birth = fil_K_.value_by_sorted_id(birth_idx);
                dim_type dim = fil_K_.get_cell(birth_idx).dim();
                // K.infinity() will return +inf or -inf depending on
                // negate; plus_inf is max of size_t
                im_diagrams_.add_point(dim, birth, fil_K_.infinity(), birth_idx, plus_inf, fil_K_.get_id_by_sorted_id(birth_idx), plus_inf);
                n_inf_points++;
            }
            if (params_.verbose) std::cerr << "image diagrams, infinite points done, # points at infinity " << n_inf_points << std::endl;
        }
    } // image diagrams

    const Dgms& get_kernel_diagrams() const
    {
        if (not params_.kernel)
            throw std::runtime_error("kernel diagrams were not computed because params.kernel was false in constructor");
        return ker_diagrams_;
    }

    const Dgms& get_image_diagrams() const
    {
        if (not params_.image)
            throw std::runtime_error("image diagrams were not computed because params.image was false in constructor");
        return im_diagrams_;
    }

    const Dgms& get_cokernel_diagrams() const
    {
        if (not params_.cokernel)
            throw std::runtime_error("cokernel diagrams were not computed because params.cokernel was false in constructor");
        return cok_diagrams_;
    }

    const Dgms& get_domain_diagrams() const
    {
        // these are always computed
        return dom_diagrams_;
    }

    const Dgms& get_codomain_diagrams() const
    {
        if (not params_.codomain)
            throw std::runtime_error("codomain diagrams were not computed because params.codomain was false in constructor");
        return cod_diagrams_;
    }

	const std::vector<size_t>& get_old_order_to_new() const
	{
		return old_order_to_new_;
	}

	const std::vector<size_t>& get_new_order_to_old() const
	{
		return new_order_to_old_;
	}

	// sorted_id in K for each sorted_id in L (every cell of L is in K, so all entries are valid).
	// Exposed for the mixup-barcode matching, which locates each L cell in K in bulk.
	const std::vector<size_t>& get_sorted_L_to_sorted_K() const
	{
		return sorted_L_to_sorted_K_;
	}

};

// Concise human-readable summary: the complex sizes, max dimension, and the point count
// of each diagram family that was requested (kernel / image / cokernel). The full reduced
// triples and reindexing tables are omitted -- this is the pretty (operator<<) form.
template<typename Cell, typename Real_, int P>
std::ostream& operator<<(std::ostream& out, const KerImCokReduced<Cell, Real_, P>& kicr)
{
    using KICR = KerImCokReduced<Cell, Real_, P>;
    auto n_points = [](const typename KICR::Dgms& dgms) {
        size_t n = 0;
        for(size_t d = 0; d < dgms.n_dims(); ++d)
            n += dgms[d].size();
        return n;
    };
    out << "KerImCokReduced(max_dim=" << kicr.max_dim_
        << ", |K|=" << kicr.fil_K_.size() << ", |L|=" << kicr.fil_L_.size();
    if (kicr.params_.kernel)   out << ", kernel=" << n_points(kicr.ker_diagrams_) << " pts";
    if (kicr.params_.image)    out << ", image=" << n_points(kicr.im_diagrams_) << " pts";
    if (kicr.params_.cokernel) out << ", cokernel=" << n_points(kicr.cok_diagrams_) << " pts";
    out << ")";
    return out;
}
} // namespace oineus
