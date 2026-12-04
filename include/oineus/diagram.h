#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>
#include <string>
#include <iostream>
#include <ostream>
#include <fstream>
#include <stdexcept>
#include <limits>

#include "common_defs.h"

namespace oineus {

    template<typename T>
    struct DgmPoint {
        T birth;
        T death;

        size_t birth_index {k_invalid_index};
        size_t death_index {k_invalid_index};
		size_t birth_index_unsorted {k_invalid_index};
        size_t death_index_unsorted {k_invalid_index};

        id_type id {0};

        DgmPoint() = default;
        DgmPoint(const DgmPoint&) = default;
        DgmPoint(DgmPoint&&) noexcept = default;
        DgmPoint& operator=(const DgmPoint&) = default;
        DgmPoint& operator=(DgmPoint&&) noexcept = default;

        DgmPoint(T b, T d)
                :birth(b), death(d) { };

        DgmPoint(T b, T d, size_t b_i, size_t d_i)
                :birth(b), death(d), birth_index(b_i), death_index(d_i) { };

		DgmPoint(T b, T d, size_t b_i, size_t d_i, size_t b_i_us, size_t d_i_us)
                :birth(b), death(d), birth_index(b_i), death_index(d_i), birth_index_unsorted(b_i_us), death_index_unsorted(d_i_us) { };

        T persistence() const { return std::abs(death - birth); }
        // k_invalid_index for an essential point (or a point without indices)
        size_t index_persistence() const
        {
            if (birth_index == k_invalid_index or death_index == k_invalid_index)
                return k_invalid_index;
            return death_index > birth_index ? death_index - birth_index : birth_index - death_index;
        }

        T& operator[](int index)
        {
            switch(index) {
            case 0 :return birth;
            case 1 :return death;
            default:throw std::out_of_range("DgmPoint has only 2 coordinates.");
            }
        }

        const T& operator[](int index) const
        {
            switch(index) {
            case 0 :return birth;
            case 1 :return death;
            default:throw std::out_of_range("DgmPoint has only 2 coordinates.");
            }
        }

        // if we want indices, T will be integral and won't have infinity;
        // then lowest and max will be used to represent points at infinity
        // unsigned (index) diagrams have no -inf: lowest() is 0, a valid index
        static bool is_minus_inf(T x)
        {
            if constexpr (std::is_unsigned_v<T>)
                return false;
            else
                return x == minus_inf();
        }
        static bool is_plus_inf(T x) { return x == plus_inf(); }

        static constexpr T plus_inf()
        {
            if constexpr (std::numeric_limits<T>::has_infinity)
                return std::numeric_limits<T>::infinity();
            else
                return std::numeric_limits<T>::max();
        }

        static constexpr T minus_inf()
        {
            if constexpr (std::numeric_limits<T>::has_infinity)
                return -std::numeric_limits<T>::infinity();
            else
                return std::numeric_limits<T>::lowest();
        }

        bool is_inf() const
        {
            return is_plus_inf(birth) or is_plus_inf(death) or is_minus_inf(birth) or is_minus_inf(death);
        }

        bool is_diagonal() const
        {
            return birth == death;
        }

    };

    template<class R>
    bool operator==(const DgmPoint<R>& a, const DgmPoint<R>& b)
    {
        return a.birth == b.birth and a.death == b.death and a.birth_index == b.birth_index and a.death_index == b.death_index;
    }

    template<class R>
    bool operator!=(const DgmPoint<R>& a, const DgmPoint<R>& b)
    {
        return !(a == b);
    }

    // compare by persistence first
    template<class R>
    bool operator<(const DgmPoint<R>& a, const DgmPoint<R>& b)
    {
        R pers = a.persistence();
        R other_pers = b.persistence();
        return std::tie(pers, a.birth, a.death, a.birth_index, a.death_index) < std::tie(other_pers, b.birth, b.death, b.birth_index, b.death_index);
    }

    template<class R>
    bool operator<=(const DgmPoint<R>& a, const DgmPoint<R>& b)
    {
        return a < b or a == b;
    }

    template<class R>
    bool operator>(const DgmPoint<R>& a, const DgmPoint<R>& b)
    {
        R pers = a.persistence();
        R other_pers = b.persistence();
        return std::tie(pers, a.birth, a.death, a.birth_index, a.death_index) > std::tie(other_pers, b.birth, b.death, b.birth_index, b.death_index);
    }

    template<class R>
    bool operator>=(const DgmPoint<R>& a, const DgmPoint<R>& b)
    {
        return a > b or a == b;
    }

    template<typename T>
    std::string to_string_possible_inf(const T& a)
    {
        if (DgmPoint<T>::is_minus_inf(a))
            return "-inf";
        else if (DgmPoint<T>::is_plus_inf(a))
            return "inf";
        else
            return std::to_string(a);
    }

    template<typename T>
    std::ostream& operator<<(std::ostream& out, const DgmPoint<T>& p)
    {
        out << "(" << to_string_possible_inf<T>(p.birth) << ", " << to_string_possible_inf<T>(p.death) << ", birth_index=" << p.birth_index << ", death_index=" << p.death_index << ")";
        return out;
    }

    // Cell-type-erased snapshot of the filtration data the NON-RELATIVE diagram
    // extraction needs: per-sorted_id value / dimension / original (unsorted) id, plus
    // the filtration size, max dimension, and filtration-order infinity. Built once by
    // Filtration::values_view() and consumed by VRUDecomposition::diagram_general* so the
    // heavy diagram code is compiled ONCE (parameterized on Real/Int only) instead of once
    // per cell type. Why a copy of `values`: filtration values live INSIDE the cell objects
    // (cells_[i].get_value()), so there is no contiguous Real array to borrow -- the O(n)
    // copy is the price of erasing the cell type, and it is the same order as the col_to_low
    // / is_pivot_row buffers the extraction already allocates. sorted_id_to_id_ is already
    // contiguous and is BORROWED (the source Filtration outlives the diagram call); the tiny
    // dim_first/dim_last range arrays are copied. `dualize` is applied by the caller (a
    // Decomposition member), so index_in_filtration needs only the size. The relative
    // (kernel/image/cokernel) diagram path stays cell-typed -- it dereferences cell uids --
    // and does not use this view.
    template<class Real, class Int>
    struct FiltrationValues {
        size_t n {0};
        dim_type max_dim_ {0};
        Real infinity_ {};
        std::vector<Real> values_;                            // owned: value per sorted_id
        const std::vector<Int>* sorted_id_to_id_ {nullptr};   // borrowed: sorted_id -> original id
        std::vector<Int> dim_first_;                          // small copy (max_dim + 1 entries)
        std::vector<Int> dim_last_;

        size_t size() const { return n; }
        dim_type max_dim() const { return max_dim_; }
        Real infinity() const { return infinity_; }

        size_t index_in_filtration(size_t matrix_idx, bool dualize) const
        { return dualize ? n - matrix_idx - 1 : matrix_idx; }

        Real value_by_sorted_id(Int sorted_id) const { return values_[static_cast<size_t>(sorted_id)]; }
        Int get_id_by_sorted_id(Int sorted_id) const { return (*sorted_id_to_id_)[static_cast<size_t>(sorted_id)]; }

        dim_type dim_by_sorted_id(Int sorted_id) const
        {
            for(dim_type d = 0; d < static_cast<dim_type>(dim_first_.size()); ++d)
                if (dim_first_[d] <= sorted_id and dim_last_[d] >= sorted_id)
                    return d;
            throw std::runtime_error("FiltrationValues::dim_by_sorted_id: sorted_id out of range");
        }
    };

    template<typename Real_>
    struct Diagrams {
        using Real = Real_;

        using Point = DgmPoint<Real>;
        using Dgm = std::vector<Point>;
        using IndexDgm = std::vector<DgmPoint<size_t>>;

        Diagrams() = default;

        // Construct diagrams in dimensions [0, max_dim].
        explicit Diagrams(dim_type max_dim)
                :diagram_in_dimension_(max_dim + 1)
        { }

        Diagrams(const Diagrams&) = default;
        Diagrams(Diagrams&&) noexcept = default;
        Diagrams& operator=(const Diagrams&) = default;
        Diagrams& operator=(Diagrams&&) noexcept = default;

        std::vector<Dgm> diagram_in_dimension_;

        [[nodiscard]] size_t n_dims() const noexcept { return diagram_in_dimension_.size(); }

        void pad_to_dim(dim_type new_top_dim)
        {
            const size_t new_size = new_top_dim + 1;
            if (diagram_in_dimension_.size() < new_size)
                diagram_in_dimension_.resize(new_size);
        }

        void trim_to_dim(dim_type max_dim)
        {
            const size_t new_size = max_dim + 1;
            if (diagram_in_dimension_.size() > new_size)
                diagram_in_dimension_.resize(new_size);
        }

        Dgm get_diagram_in_dimension(dim_type d) const
        {
            return diagram_in_dimension_.at(d);
        }

        IndexDgm get_index_diagram_in_dimension(dim_type d) const
        {
            IndexDgm index_dgm;

            // just duplicate information for now: birth and death are also indices
            for(const Point& p : diagram_in_dimension_.at(d)) {
                index_dgm.emplace_back(p.birth_index, p.death_index, p.birth_index, p.death_index);
            }

            return index_dgm;
        }

        Dgm& extract(dim_type i) { return diagram_in_dimension_.at(i); }
        Dgm& operator[](size_t d) { return diagram_in_dimension_.at(d); }
        const Dgm& operator[](size_t d) const { return diagram_in_dimension_.at(d); }

		void add_point(dim_type dim, Real birth_value, Real death_value, size_t birth_index, size_t death_index)
        {
            diagram_in_dimension_.at(dim).emplace_back(birth_value, death_value, birth_index, death_index);
        }

        void add_point(dim_type dim, Real birth_value, Real death_value, size_t birth_index, size_t death_index, size_t birth_index_unsorted, size_t death_index_unsorted)
        {
            diagram_in_dimension_.at(dim).emplace_back(birth_value, death_value, birth_index, death_index, birth_index_unsorted, death_index_unsorted);
        }

        void sort()
        {
            for(auto& points: diagram_in_dimension_) {
                std::sort(points.begin(), points.end(), [](const Point& a, const Point& b) { return a > b; });
            }
        }

        void save_as_txt(std::string fname, std::string extension = "txt", int prec = 4) const
        {
            for(dim_type dim = 0; dim < diagram_in_dimension_.size(); ++dim) {
                const auto& points = diagram_in_dimension_[dim];

                if (points.empty())
                    continue;

                std::string fname_dim = fname + "." + std::to_string(dim) + extension;

                std::ofstream f(fname_dim);
                if (!f.good()) {
                    std::cerr << "Cannot open file " << fname_dim << std::endl;
                    throw std::runtime_error("Cannot write diagram");
                }

                f.precision(prec);

                for(const auto& p: points)
                    f << p << "\n";

                f.close();
            }
        }

        bool operator==(const Diagrams& other) const
        {
            return diagram_in_dimension_ == other.diagram_in_dimension_;
        }

        bool operator!=(const Diagrams& other) const
        {
            return !(*this == other);
        }
    };

} // namespace oineus


namespace std {
    template<class T>
    struct hash<oineus::DgmPoint<T>> {
        std::size_t operator()(const oineus::DgmPoint<T>& p) const
        {
            std::size_t seed = 0;
            oineus::hash_combine(seed, p.birth);
            oineus::hash_combine(seed, p.death);
            oineus::hash_combine(seed, p.birth_index);
            oineus::hash_combine(seed, p.death_index);
//            oineus::hash_combine(seed, p.id);
            return seed;
        }
    };
};


//  template<class Cont>
//    std::string container_to_string(const Cont& v)
//    {
//        std::stringstream ss;
//        ss << "[";
//        for(auto x_iter = v.begin(); x_iter != v.end(); ) {
//            ss << *x_iter;
//            x_iter = std::next(x_iter);
//            if (x_iter != v.end())
//                ss << ", ";
//        }
////        for(const auto& x : v) {
////            ss << x << ", ";
////        }
//        ss << "]";
//        return ss.str();
//    }
