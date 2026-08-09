#pragma once

#include <bits/stdc++.h>
#include "tensor.hpp"
#include "ops.hpp"
#include "activ.hpp"

namespace bn {

// (param, its gradient) pairs produced by backprop, consumed by optimizers
using GradList = std::vector<std::pair<Tensor*, Tensor>>;

class Layer {
public:
    std::vector<std::shared_ptr<Tensor>> param;

    bool built = false;

    std::function<std::vector<std::shared_ptr<Tensor>>(const Tensor&)> build_fn;
    std::function<Tensor(const Tensor&)> forward_fn;
    std::function<std::pair<Tensor, std::vector<Tensor>>(const Tensor&)> backward_fn;

    Layer(std::function<std::vector<std::shared_ptr<Tensor>>(const Tensor&)> f1,
          std::function<Tensor(const Tensor&)> f2,
          std::function<std::pair<Tensor, std::vector<Tensor>>(const Tensor&)> f3) {
        this->build_fn = f1;
        this->forward_fn = f2;
        this->backward_fn = f3;
    }

    void build(const Tensor& x) {
        if (built) return;

        this->param = build_fn(x);

        this->built = true;
    }

    Tensor forward(const Tensor& x) {
        if (!built) build(x);

        return forward_fn(x);
    }

    // returns {dx (gradient to pass upstream), grads (one per param, aligned with param)}
    std::pair<Tensor, std::vector<Tensor>> backward(const Tensor& up_grad) {
        assert(built);
        return backward_fn(up_grad);
    }
};

//factories
Layer Dense(size_t units, Activation activ = linear) {
    auto W = std::make_shared<Tensor>();
    auto b = std::make_shared<Tensor>();

    auto input = std::make_shared<Tensor>();
    auto z = std::make_shared<Tensor>();

    return Layer(
        [W, b, units](const Tensor& x){
            size_t in = x.shape.back();

            *W = Tensor({in, units});
            *b = Tensor({units});

            // Xavier (Glorot) uniform init
            float limit = std::sqrt(6.0f / static_cast<float>(in + units));
            std::uniform_real_distribution<float> dist(-limit, limit);
            std::mt19937 rng(std::random_device{}());

            for (float& w : W->data)
                w = dist(rng);

            return std::vector<std::shared_ptr<Tensor>>{W, b};
        },

        // forward
        [input, z, W, b, activ](const Tensor& X) {
            *input = X;
            *z = ops::matmul(X, *W) + *b;

            return activ.forward(*z);
        },

        // backward: returns {dx, {dW, db}}
        [input, z, W, activ](const Tensor& up_grad) {
            Tensor dZ = activ.backward(*z, up_grad);

            std::vector<Tensor> grads;
            grads.push_back(ops::matmul(ops::transpose(*input), dZ));
            grads.push_back(ops::reduce_sum(dZ, 0));

            return std::make_pair(ops::matmul(dZ, ops::transpose(*W)), grads);
        }
    );
}

}
