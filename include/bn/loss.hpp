#pragma once
#include <bits/stdc++.h>
#include <cassert>
#include <functional>
#include "activ.hpp"
#include "ops.hpp"
#include "tensor.hpp"

namespace bn {

struct Loss {
    std::function<float(const Tensor&, const Tensor&)> forward;
    std::function<Tensor(const Tensor&, const Tensor&)> backward;
};

float clamp_eps(float v) {
    return std::clamp(v, 1e-7f, 1.0f - 1e-7f);
}

// MSE
float mse_fn(const Tensor& pred, const Tensor& target) {
    return ops::mean(ops::square(pred - target));
}

Tensor mse_back_fn(const Tensor& pred, const Tensor& target) {
    return (pred - target) * (2.0f / static_cast<float>(pred.size()));
}

// BCE
float bce_fn(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    Tensor p = ops::element_wise(pred, clamp_eps);
    Tensor term = target * ops::log(p) + (1.0f - target) * ops::log(1.0f - p);

    return -ops::mean(term);
}

Tensor bce_back_fn(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    Tensor p = ops::element_wise(pred, clamp_eps);

    return (p - target) / (p * (1.0f - p)) / static_cast<float>(pred.size());
}

// CE
float cross_entropy_fn(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);
    assert(pred.ndim() >= 1);

    Tensor p = ops::element_wise(pred, clamp_eps);
    float rows = static_cast<float>(pred.size() / pred.shape.back());

    return -ops::sum(target * ops::log(p)) / rows;
}

Tensor cross_entropy_back_fn(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);
    assert(pred.ndim() >= 1);

    Tensor p = ops::element_wise(pred, clamp_eps);
    float rows = static_cast<float>(pred.size() / pred.shape.back());

    return target * (-1.0f / rows) / p;
}

// optimize softmax + cross entropy for output
float softmax_cross_entropy_fn(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);
    assert(pred.ndim() >= 1);

    size_t axis = pred.ndim() - 1;

    Tensor mx = ops::reduce_max(pred, axis, true);
    Tensor log_sum = mx + ops::log(ops::reduce_sum(ops::exp(pred - mx), axis, true));
    Tensor dot = ops::reduce_sum(target * pred, axis, true);

    return ops::mean(log_sum - dot);
}

Tensor softmax_cross_entropy_back_fn(const Tensor& logits, const Tensor& target) {
    assert(logits.shape == target.shape);
    assert(logits.ndim() >= 1);

    float rows = static_cast<float>(logits.size() / logits.shape.back());

    return (softmax_fn(logits) - target) / rows;
}

Loss mse{mse_fn, mse_back_fn};
Loss bce{bce_fn, bce_back_fn};
Loss cross_entropy{cross_entropy_fn, cross_entropy_back_fn};
Loss softmax_cross_entropy{softmax_cross_entropy_fn, softmax_cross_entropy_back_fn};

}
