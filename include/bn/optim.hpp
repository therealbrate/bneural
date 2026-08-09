#pragma once
#include <bits/stdc++.h>
#include <cassert>
#include <functional>
#include "layer.hpp"

namespace bn {

struct Optimizer {
    std::function<void(const GradList&)> step;
};

Optimizer SGD(float lr) {
    return Optimizer{[lr](const GradList& grads) {
        for (auto& [param, grad] : grads) {
            assert(param->shape == grad.shape);

            for (size_t j = 0; j < param->size(); ++j)
                param->data[j] -= lr * grad.data[j];
        }
    }};
}

Optimizer Adam(float lr, float beta1 = 0.9f, float beta2 = 0.999f, float eps = 1e-8f) {
    struct Cache {
        Tensor m, v;
        size_t t = 0;
    };

    // per-param running moments, keyed by the stable param address
    auto cache = std::make_shared<std::map<const Tensor*, Cache>>();

    return Optimizer{[lr, beta1, beta2, eps, cache](const GradList& grads) {
        for (auto& [param, grad] : grads) {
            assert(param->shape == grad.shape);

            Cache& c = (*cache)[param];

            if (c.m.shape != param->shape) {   // lazy: params are built on first forward
                c.m = Tensor(param->shape);
                c.v = Tensor(param->shape);
            }

            ++c.t;   // per-param update count (== epoch count here)

            float bc1 = 1.0f - std::pow(beta1, static_cast<float>(c.t));
            float bc2 = 1.0f - std::pow(beta2, static_cast<float>(c.t));

            for (size_t j = 0; j < param->size(); ++j) {
                c.m.data[j] = beta1 * c.m.data[j] + (1.0f - beta1) * grad.data[j];
                c.v.data[j] = beta2 * c.v.data[j] + (1.0f - beta2) * grad.data[j] * grad.data[j];

                param->data[j] -= lr * (c.m.data[j] / bc1) / (std::sqrt(c.v.data[j] / bc2) + eps);
            }
        }
    }};
}

}
