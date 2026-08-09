#pragma once
#include <bits/stdc++.h>
#include "tensor.hpp"
#include "ops.hpp"

namespace bn {

Tensor linear_fn(const Tensor& a) {
    return a;
}

Tensor linear_back_fn(const Tensor&, const Tensor& up_grad) {
    return up_grad;
}

float sigmoid_scalar(float x) {
    if (x > 0) return 1 / (1 + std::exp(-x));

    float e = std::exp(x);
    return e / (1 + e);
}

Tensor sigmoid_fn(const Tensor& x) {
    return ops::element_wise(x, sigmoid_scalar);
}

Tensor sigmoid_back_fn(const Tensor& x,const Tensor& up_grad) {
    Tensor s = sigmoid_fn(x);
    return s * (1.0f - s) * up_grad;
}

float relu_scalar(float x) {
    return (x > 0) ? x : 0;
}

Tensor relu_fn(const Tensor& x) {
    return ops::element_wise(x, relu_scalar);
}

Tensor relu_back_fn(const Tensor& x, const Tensor& up_grad) {
    Tensor mask = ops::element_wise(x, [](float v) { return v > 0 ? 1.0f : 0.0f; });
    return mask * up_grad;
}

Tensor softmax_fn(const Tensor& x) {
    size_t axis = x.ndim() - 1;

    Tensor e = ops::exp(x - ops::reduce_max(x, axis, true));
    return e / ops::reduce_sum(e, axis, true);
}

Tensor softmax_back_fn(const Tensor& x, const Tensor& up_grad) {
    Tensor s = softmax_fn(x);
    size_t axis = x.ndim() - 1;

    Tensor dot = ops::reduce_sum(up_grad * s, axis, true);
    return s * (up_grad - dot);
}

struct Activation {
    std::function<Tensor(const Tensor&)> forward;
    std::function<Tensor(const Tensor&, const Tensor&)> backward;
};

Activation linear{linear_fn, linear_back_fn};

Activation sigmoid{sigmoid_fn, sigmoid_back_fn};

Activation relu{relu_fn, relu_back_fn};

Activation softmax{softmax_fn, softmax_back_fn};

}