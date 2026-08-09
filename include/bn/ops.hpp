#pragma once
#include "tensor.hpp"
#include <cassert>

namespace bn {

Tensor operator+(const Tensor& a, const Tensor& b) {
    if (a.shape == b.shape) {

        Tensor res(a.shape);

        for (size_t i = 0; i< a.size(); ++i)
            res.data[i] = a.data[i] + b.data[i];

        return res;

    }

    //broadcast
    if (a.ndim() == 2 && b.ndim() == 1 && a.shape[1] == b.shape[0]) {
        Tensor res(a.shape);

        for (size_t i = 0; i<a.shape[0]; ++i) {
            for (size_t j=0; j<a.shape[1]; ++j) {
                res({i, j}) = a({i, j}) + b({j});
            }
        }

        return res;
    }

    if (a.ndim() == 2 && b.ndim() == 2 && b.shape[0] == 1 && a.shape[1] == b.shape[1]) {

        Tensor res(a.shape);

        for (size_t i = 0; i < a.shape[0]; ++i) {
            for (size_t j = 0; j < a.shape[1]; ++j) {
                res({i, j}) = a({i, j}) + b({0, j});
            }
        }

        return res;
    }

    assert(false);
}

Tensor operator-(const Tensor& a, const Tensor& b) {
    assert(a.shape == b.shape);

    Tensor res(a.shape);

    for (size_t i=0; i<a.size(); ++i)
        res.data[i] = a.data[i] - b.data[i];
    
    return res;
}

Tensor operator*(const Tensor& a, const Tensor& b) {
    assert(a.shape == b.shape);

    Tensor res(a.shape);

    for (size_t i=0; i<a.size(); ++i)
        res.data[i] = a.data[i] * b.data[i];
    
    return res;
}

Tensor operator/(const Tensor& a, const Tensor& b) {
    assert(a.shape == b.shape);

    Tensor res(a.shape);

    for (size_t i=0; i<a.size(); ++i)
        res.data[i] = a.data[i] / b.data[i];
    
    return res;
}

Tensor operator+(const Tensor& a, float val) {
    Tensor res(a.shape);

    for (size_t i=0; i<a.size(); ++i)
        res.data[i] = a.data[i] + val;
    
    return res;
}

Tensor operator+(float val, const Tensor& a) {
    return a + val;
}

Tensor operator*(const Tensor& a, float val) {
    Tensor res(a.shape);

    for (size_t i=0; i<a.size(); ++i)
        res.data[i] = a.data[i] * val;
    
    return res;
}

Tensor operator*(float val, const Tensor& a) {
    return a * val;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    assert(a.ndim() == 2);
    assert(b.ndim() == 2);

    size_t m = a.shape[0], n1 = a.shape[1];
    size_t n2 = b.shape[0], k = b.shape[1];

    assert(n1 == n2);

    Tensor res({m, k});

    for (size_t i = 0; i < m; ++i) {
        for (size_t j = 0; j < k; ++j) {
            for (size_t x = 0; x < n1; ++x)
                res({i, j}) += a({i, x}) * b({x, j});
        }
    }

    return res;
}

Tensor transpose(const Tensor& x) {
    assert(x.ndim() == 2);

    size_t rows = x.shape[0];
    size_t cols = x.shape[1];

    Tensor result({cols, rows});

    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j)
            result({j, i}) = x({i, j});
    }

    return result;
}

}