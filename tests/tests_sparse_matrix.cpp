#include <catch2/catch_test_macros.hpp>

#include <type_traits>

#include <oineus/column_repr.h>
#include <oineus/sparse_matrix.h>

using namespace oineus;

using Int = int;

template<class RTraits>
void check_r_matrix_traits(ColumnRepr expected_repr)
{
    static_assert(std::is_empty_v<RTraits>);
    static_assert(not std::is_polymorphic_v<RTraits>);

    REQUIRE(RTraits::column_repr == expected_repr);

    typename RTraits::Column stored{0, 2, 4};
    const typename RTraits::Column pivot{1, 2, 5};
    typename RTraits::CachedColumn cached;
    RTraits::reserve(cached, 8);
    RTraits::load_to_cache(stored, cached);
    RTraits::add_to_cached(pivot, cached);

    REQUIRE_FALSE(RTraits::is_zero(cached));
    REQUIRE(RTraits::low(cached) == 5);

    typename RTraits::Column materialized;
    RTraits::load_from_cache(cached, materialized);
    REQUIRE((materialized == typename RTraits::Column{0, 1, 4, 5}));

    auto* allocated = RTraits::load_from_cache(cached);
    REQUIRE(allocated != nullptr);
    REQUIRE(*allocated == materialized);
    delete allocated;
}

template<class RVTraits>
void check_rv_matrix_traits(ColumnRepr expected_repr)
{
    static_assert(std::is_empty_v<RVTraits>);
    static_assert(not std::is_polymorphic_v<RVTraits>);

    using Column = typename RVTraits::Column;
    using StoredColumn = typename Column::Column;

    REQUIRE(RVTraits::column_repr == expected_repr);

    Column stored(StoredColumn{0, 2}, StoredColumn{1, 3});
    const Column pivot(StoredColumn{2, 4}, StoredColumn{0, 3});
    typename RVTraits::CachedColumn cached;
    RVTraits::reserve(cached, 8);
    RVTraits::load_to_cache(stored, cached);
    RVTraits::add_to_cached(pivot, cached);

    REQUIRE_FALSE(RVTraits::is_zero(cached));
    REQUIRE(RVTraits::low(cached) == 4);

    auto* materialized = RVTraits::load_from_cache(cached);
    REQUIRE(materialized != nullptr);
    REQUIRE((materialized->r_column == StoredColumn{0, 4}));
    REQUIRE((materialized->v_column == StoredColumn{0, 1}));
    delete materialized;

    const Column zero_r(StoredColumn{}, StoredColumn{7});
    RVTraits::load_to_cache(zero_r, cached);
    REQUIRE(RVTraits::is_zero(cached));
    materialized = RVTraits::load_from_cache(cached);
    REQUIRE(materialized != nullptr);
    REQUIRE(materialized->r_column.empty());
    REQUIRE((materialized->v_column == StoredColumn{7}));
    delete materialized;

    auto resolved = RVTraits::make_resolved(StoredColumn{1, 3}, 6);
    REQUIRE((resolved.r_column == StoredColumn{1, 3}));
    REQUIRE((resolved.v_column == StoredColumn{6}));
}

TEST_CASE("Concrete matrix traits share storage and specialize cache")
{
    using SetR = SetRMatrixTraits<Int>;
    using HeapR = HeapRMatrixTraits<Int>;
    using FullR = FullRMatrixTraits<Int>;
    using BitTreeR = BitTreeRMatrixTraits<Int>;
    using SetRV = SetRVMatrixTraits<Int>;
    using HeapRV = HeapRVMatrixTraits<Int>;
    using FullRV = FullRVMatrixTraits<Int>;
    using BitTreeRV = BitTreeRVMatrixTraits<Int>;

    static_assert(std::is_same_v<typename SetR::Column,
                                 typename HeapR::Column>);
    static_assert(std::is_same_v<typename SetR::Column,
                                 typename FullR::Column>);
    static_assert(std::is_same_v<typename SetR::Column,
                                 typename BitTreeR::Column>);
    static_assert(std::is_same_v<typename SetRV::AMatrix,
                                 typename HeapRV::AMatrix>);
    static_assert(std::is_same_v<typename SetRV::AMatrix,
                                 typename FullRV::AMatrix>);
    static_assert(std::is_same_v<typename SetRV::AMatrix,
                                 typename BitTreeRV::AMatrix>);

    check_r_matrix_traits<SetR>(ColumnRepr::Set);
    check_r_matrix_traits<HeapR>(ColumnRepr::Heap);
    check_r_matrix_traits<FullR>(ColumnRepr::Full);
    check_r_matrix_traits<BitTreeR>(ColumnRepr::BitTree);

    check_rv_matrix_traits<SetRV>(ColumnRepr::Set);
    check_rv_matrix_traits<HeapRV>(ColumnRepr::Heap);
    check_rv_matrix_traits<FullRV>(ColumnRepr::Full);
    check_rv_matrix_traits<BitTreeRV>(ColumnRepr::BitTree);
}

TEST_CASE("Matrix creation")
{
    {
        SparseMatrix<Int> m(2, 3);
        REQUIRE((m.n_rows() == 2 and m.n_cols() == 3 and m.is_col_zero(0) and m.is_col_zero(1) and m.is_col_zero(2) and m.is_row_zero(0) and m.is_row_zero(1) and m.sanity_check()));
    }

    {
        SparseColumn<Int> col_0 { 0, 1, 2 };
        SparseColumn<Int> col_1 { 0, 1 };
        SparseMatrix<Int>::Data col_data { col_0, col_1 };
        SparseMatrix<Int> m(col_data, 3, true);

        SparseColumn<Int> row_0 { 0, 1 };
        SparseColumn<Int> row_1 { 0, 1 };
        SparseColumn<Int> row_2 { 0 };
        REQUIRE((m.n_rows() == 3 and m.n_cols() == 2 and m.row(0) == row_0 and m.row(1) == row_1 and m.row(2) == row_2 and m.sanity_check()));
    }
}

TEST_CASE("Generic transpose parallel branch returns row format")
{
    std::vector<std::vector<Int>> col_format(45);
    for (Int col_idx = 0; col_idx < static_cast<Int>(col_format.size()); ++col_idx) {
        col_format[col_idx].push_back(col_idx % 4);
        if (col_idx % 3 == 0) {
            col_format[col_idx].push_back(4);
        }
    }

    std::vector<std::vector<Int>> expected(5);
    for (Int col_idx = 0; col_idx < static_cast<Int>(col_format.size()); ++col_idx) {
        for (Int row_idx : col_format[col_idx]) {
            expected[row_idx].push_back(col_idx);
        }
    }

    auto row_format = oineus::transpose(col_format, 5, 2);

    REQUIRE(row_format == expected);
}
