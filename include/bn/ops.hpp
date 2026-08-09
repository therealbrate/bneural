#pragma once
#include "tensor.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <vector>

namespace bn {

namespace ops {

// numpy-style broadcast
std::vector<size_t> broadcast_shape(const std::vector<size_t>& a, const std::vector<size_t>& b) {
    size_t ndim = std::max(a.size(), b.size());
    std::vector<size_t> shape(ndim);

    for (size_t i = 0; i < ndim; ++i) {
        size_t ai = i < a.size() ? a[a.size() - 1 - i] : 1;
        size_t bi = i < b.size() ? b[b.size() - 1 - i] : 1;

        assert(ai == bi || ai == 1 || bi == 1);

        shape[ndim - 1 - i] = std::max(ai, bi);
    }

    return shape;
}

// Map one output coordinate (in a broadcast result) to the source coordinate
// for a tensor of `shape`: size-1 dims stretch, so they read coordinate 0.
std::vector<size_t> broadcast_index(const std::vector<size_t>& out_index,
                                    const std::vector<size_t>& shape) {
    std::vector<size_t> index(shape.size());

    size_t offset = out_index.size() - shape.size();

    for (size_t i = 0; i < shape.size(); ++i)
        index[i] = shape[i] == 1 ? 0 : out_index[offset + i];

    return index;
}

Tensor binary_op(const Tensor& a, const Tensor& b, std::function<float(float, float)> op) {
    if (a.shape == b.shape) {
        Tensor res(a.shape);

        for (size_t i = 0; i < a.size(); ++i)
            res.data[i] = op(a.data[i], b.data[i]);

        return res;
    }

    std::vector<size_t> out = broadcast_shape(a.shape, b.shape);
    Tensor res(out);

    for (size_t i = 0; i < res.size(); ++i) {
        auto oi = res.unravel_index(i);

        auto ia = broadcast_index(oi, a.shape);
        auto ib = broadcast_index(oi, b.shape);

        res.data[i] = op(a(ia), b(ib));
    }

    return res;
}

// ----- binary -----

Tensor add(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x + y; });
}

Tensor subtract(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x - y; });
}

Tensor multiply(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x * y; });
}

Tensor divide(const Tensor& a, const Tensor& b) {
    return binary_op(a, b, [](float x, float y) { return x / y; });
}

// x op v
Tensor add(const Tensor& x, float v) {
    return binary_op(x, Tensor(x.shape, v), [](float a, float b) { return a + b; });
}

Tensor subtract(const Tensor& x, float v) {
    return binary_op(x, Tensor(x.shape, v), [](float a, float b) { return a - b; });
}

Tensor multiply(const Tensor& x, float v) {
    return binary_op(x, Tensor(x.shape, v), [](float a, float b) { return a * b; });
}

Tensor divide(const Tensor& x, float v) {
    return binary_op(x, Tensor(x.shape, v), [](float a, float b) { return a / b; });
}

// v op x
Tensor add(float v, const Tensor& x) {
    return add(x, v);
}

Tensor subtract(float v, const Tensor& x) {
    return binary_op(Tensor(x.shape, v), x, [](float a, float b) { return a - b; });
}

Tensor multiply(float v, const Tensor& x) {
    return multiply(x, v);
}

Tensor divide(float v, const Tensor& x) {
    return binary_op(Tensor(x.shape, v), x, [](float a, float b) { return a / b; });
}

// ----- unary -----

Tensor element_wise(const Tensor& x, std::function<float(float)> fn) {
    Tensor res(x.shape);

    for (size_t i = 0; i < x.size(); ++i)
        res.data[i] = fn(x.data[i]);

    return res;
}

Tensor exp(const Tensor& x) {
    return element_wise(x, [](float v) { return std::exp(v); });
}

Tensor log(const Tensor& x) {
    return element_wise(x, [](float v) { return std::log(v); });
}

Tensor sqrt(const Tensor& x) {
    return element_wise(x, [](float v) { return std::sqrt(v); });
}

Tensor abs(const Tensor& x) {
    return element_wise(x, [](float v) { return std::abs(v); });
}

Tensor square(const Tensor& x) {
    return element_wise(x, [](float v) { return v * v; });
}

// ----- linear algebra -----

Tensor matmul(const Tensor& a, const Tensor& b) {
    assert(a.ndim() == 2);
    assert(b.ndim() == 2);
    assert(a.shape[1] == b.shape[0]);

    size_t m = a.shape[0];
    size_t n = a.shape[1];
    size_t k = b.shape[1];

    Tensor res({m, k});

    for (size_t i = 0; i < m; ++i) {
        size_t a_row = i * n;
        size_t r_row = i * k;

        for (size_t x = 0; x < n; ++x) {
            float av = a.data[a_row + x];
            size_t b_row = x * k;

            for (size_t j = 0; j < k; ++j)
                res.data[r_row + j] += av * b.data[b_row + j];
        }
    }

    return res;
}

Tensor transpose(const Tensor& x) {
    assert(x.ndim() == 2);

    size_t rows = x.shape[0];
    size_t cols = x.shape[1];

    Tensor result({cols, rows});

    for (size_t i = 0; i < rows; ++i)
        for (size_t j = 0; j < cols; ++j)
            result({j, i}) = x({i, j});

    return result;
}

// ----- reductions -----

float sum(const Tensor& x) {
    float s = 0.0f;

    for (size_t i = 0; i < x.size(); ++i)
        s += x.data[i];

    return s;
}

float mean(const Tensor& x) {
    assert(x.size() > 0);
    return sum(x) / static_cast<float>(x.size());
}

float var(const Tensor& x) {
    assert(x.size() > 0);

    float m = mean(x);
    float v = 0.0f;

    for (size_t i = 0; i < x.size(); ++i) {
        float d = x.data[i] - m;
        v += d * d;
    }

    return v / static_cast<float>(x.size());
}

float stddev(const Tensor& x) {
    return std::sqrt(var(x));
}

// Sum/mean/max along one axis; returns the collapsed tensor (axis removed),
// or with keepdims=true keeps the axis as size 1.
Tensor reduce_sum(const Tensor& x, size_t axis, bool keepdims = false) {
    assert(axis < x.ndim());

    std::vector<size_t> out_shape = x.shape;

    if (keepdims)
        out_shape[axis] = 1;
    else
        out_shape.erase(out_shape.begin() + axis);

    Tensor result(out_shape);

    for (size_t i = 0; i < x.size(); ++i) {
        auto in_idx = x.unravel_index(i);
        auto out_idx = in_idx;

        if (keepdims)
            out_idx[axis] = 0;
        else
            out_idx.erase(out_idx.begin() + axis);

        result(out_idx) += x.data[i];
    }

    return result;
}

Tensor reduce_mean(const Tensor& x, size_t axis) {
    return divide(reduce_sum(x, axis), static_cast<float>(x.shape[axis]));
}

Tensor reduce_max(const Tensor& x, size_t axis, bool keepdims = false) {
    assert(axis < x.ndim());

    std::vector<size_t> out_shape = x.shape;

    if (keepdims)
        out_shape[axis] = 1;
    else
        out_shape.erase(out_shape.begin() + axis);

    Tensor result(out_shape);

    for (size_t i = 0; i < x.size(); ++i) {
        auto in_idx = x.unravel_index(i);
        auto out_idx = in_idx;

        if (keepdims)
            out_idx[axis] = 0;
        else
            out_idx.erase(out_idx.begin() + axis);

        if (i == 0 || x.data[i] > result(out_idx))
            result(out_idx) = x.data[i];
    }

    return result;
}

}

// ----- operator wrappers -----

Tensor operator+(const Tensor& a, const Tensor& b) { return ops::add(a, b); }
Tensor operator-(const Tensor& a, const Tensor& b) { return ops::subtract(a, b); }
Tensor operator*(const Tensor& a, const Tensor& b) { return ops::multiply(a, b); }
Tensor operator/(const Tensor& a, const Tensor& b) { return ops::divide(a, b); }

Tensor operator+(const Tensor& x, float v) { return ops::add(x, v); }
Tensor operator-(const Tensor& x, float v) { return ops::subtract(x, v); }
Tensor operator*(const Tensor& x, float v) { return ops::multiply(x, v); }
Tensor operator/(const Tensor& x, float v) { return ops::divide(x, v); }

Tensor operator+(float v, const Tensor& x) { return ops::add(v, x); }
Tensor operator-(float v, const Tensor& x) { return ops::subtract(v, x); }
Tensor operator*(float v, const Tensor& x) { return ops::multiply(v, x); }
Tensor operator/(float v, const Tensor& x) { return ops::divide(v, x); }

}
