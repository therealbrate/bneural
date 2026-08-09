#pragma once
#include <bn/ops.hpp>
#include <bn/tensor.hpp>

#include <cmath>
#include <initializer_list>

namespace bn_tests {

using bn::Tensor;

inline Tensor vec(std::initializer_list<float> v) {
    Tensor t({v.size()});
    size_t i = 0;

    for (float x : v)
        t.data[i++] = x;

    return t;
}

inline Tensor mat(std::initializer_list<std::initializer_list<float>> rows) {
    size_t R = rows.size();
    size_t C = rows.begin()->size();

    Tensor t({R, C});

    size_t i = 0;

    for (const auto& row : rows) {
        size_t j = 0;

        for (float v : row)
            t.data[i * C + j++] = v;

        ++i;
    }

    return t;
}

inline bool near(float a, float b, float tol = 1e-5f) {
    return std::abs(a - b) <= tol;
}

inline bool tensor_near(const Tensor& a, const Tensor& b, float tol = 1e-5f) {
    if (a.shape != b.shape)
        return false;

    for (size_t i = 0; i < a.size(); ++i)
        if (std::abs(a.data[i] - b.data[i]) > tol)
            return false;

    return true;
}

// naive reference matmul for cross-checking ops::matmul (2D only)
inline Tensor matmul_ref(const Tensor& a, const Tensor& b) {
    size_t m = a.shape[0];
    size_t k = a.shape[1];
    size_t n = b.shape[1];

    Tensor res({m, n});

    for (size_t i = 0; i < m; ++i)
        for (size_t j = 0; j < n; ++j) {
            float s = 0;

            for (size_t p = 0; p < k; ++p)
                s += a.data[i * k + p] * b.data[p * n + j];

            res.data[i * n + j] = s;
        }

    return res;
}

}  // namespace bn_tests
