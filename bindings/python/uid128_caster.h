#pragma once

// nanobind type caster for unsigned __int128, used as the storage type for
// Simplex<Int>::Uid (see include/oineus/simplex.h). Converts to/from a Python
// arbitrary-precision int as (hi << 64) | lo. Once this header is included,
// every binding signature involving unsigned __int128 -- function arguments,
// return values, and STL container element types (e.g. std::unordered_map
// keyed by Uid) -- is auto-converted on the Python boundary without any
// per-binding lambda.

#include <cstdint>
#include <cstring>

#include <nanobind/nanobind.h>

#if !defined(__SIZEOF_INT128__)
#  error "uid128_caster.h requires unsigned __int128 (gcc / clang)."
#endif

namespace oineus_python {

inline bool is_py_bool_scalar(PyObject* obj) noexcept
{
    if (PyBool_Check(obj))
        return true;
    const char* tp_name = Py_TYPE(obj)->tp_name;
    return tp_name != nullptr
            && (std::strcmp(tp_name, "numpy.bool") == 0 || std::strcmp(tp_name, "numpy.bool_") == 0);
}

// Parse a Python integer-like (__index__) object into unsigned __int128.
// Rejects booleans (bool and numpy.bool_). Sets *is_int = false if obj is not an integer;
// sets *is_int = true and returns false if obj is a valid integer outside [0, 2^128).
inline bool try_parse_uint128(PyObject* obj, unsigned __int128& out, bool allow_index,
                              bool propagate_index_err, bool* is_int = nullptr)
{
    if (is_py_bool_scalar(obj)) {
        if (is_int) *is_int = false;
        return false;
    }
    nanobind::object owned;
    if (!PyLong_Check(obj)) {
        if (!allow_index || !PyIndex_Check(obj)) {
            if (is_int) *is_int = false;
            return false;
        }
        PyObject* idx = PyNumber_Index(obj);
        if (!idx) {
            if (is_int) *is_int = false;
            if (propagate_index_err)
                throw nanobind::python_error();
            PyErr_Clear();
            return false;
        }
        owned = nanobind::steal(idx);
        obj = owned.ptr();
    }
    if (is_int) *is_int = true;

    unsigned long long lo_fast = PyLong_AsUnsignedLongLong(obj);
    if (lo_fast != ~0ULL || !PyErr_Occurred()) {
        out = static_cast<unsigned __int128>(lo_fast);
        return true;
    }
    PyErr_Clear();

    nanobind::int_ x = nanobind::borrow<nanobind::int_>(obj);
    if (x < nanobind::int_(0))
        return false;
    nanobind::object hi_obj = x >> nanobind::int_(64);
    unsigned long long hi = PyLong_AsUnsignedLongLong(hi_obj.ptr());
    if (hi == ~0ULL && PyErr_Occurred()) {
        PyErr_Clear();
        return false;
    }
    unsigned long long lo = PyLong_AsUnsignedLongLongMask(obj);
    out = (static_cast<unsigned __int128>(hi) << 64) | lo;
    return true;
}

}  // namespace oineus_python

namespace nanobind::detail {

template <>
struct type_caster<unsigned __int128> {
    NB_TYPE_CASTER(unsigned __int128, const_name("int"))

    bool from_python(handle src, uint8_t flags, cleanup_list* /*cl*/) noexcept
    {
        try {
            const bool allow_index = (flags & (uint8_t) cast_flags::convert) != 0;
            return oineus_python::try_parse_uint128(src.ptr(), value, allow_index,
                                                    /*propagate_index_err=*/false);
        } catch (...) {
            PyErr_Clear();
            return false;
        }
    }

    static handle from_cpp(unsigned __int128 v, rv_policy /*policy*/, cleanup_list* /*cl*/) noexcept
    {
        try {
            int_ lo(static_cast<std::uint64_t>(v));
            int_ hi(static_cast<std::uint64_t>(v >> 64));
            return ((hi << int_(64)) | lo).release();
        } catch (...) {
            return handle();
        }
    }
};

}  // namespace nanobind::detail
