#pragma once

#include <bits/stdc++.h>
#include "tensor.hpp"
#include "ops.hpp"
#include "activ.hpp"

namespace bn {

class Layer {
public:
    std::vector<std::shared_ptr<Tensor>> param;
    std::vector<std::shared_ptr<Tensor>> grad;

    bool built = false;

    std::function<std::vector<std::shared_ptr<Tensor>>(const Tensor&)> build_fn;
    std::function<Tensor(const Tensor&)> forward_fn;
    std::function<Tensor(const Tensor&,std::vector<std::shared_ptr<Tensor>>&)> backward_fn;

    Layer(std::function<std::vector<std::shared_ptr<Tensor>>(const Tensor&)> f1, std::function<Tensor(const Tensor&)> f2,
        std::function<Tensor(const Tensor&,std::vector<std::shared_ptr<Tensor>>&)> f3
    ) {
        this->build_fn = f1;
        this->forward_fn = f2;
        this->backward_fn = f3;
    }

    void build(const Tensor& x) {
        if (built) return;

        this->param = build_fn(x);
        
        grad.clear();

        for (auto& t : param)
            grad.push_back(std::make_shared<Tensor>(t->shape));

        this->built = true;
    }

    Tensor forward(const Tensor& x) {
        if (!built) build(x);

        return forward_fn(x);
    }

    Tensor backward(const Tensor& grad) {
        assert(built);
        return backward_fn(grad, this->grad);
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

            return std::vector<std::shared_ptr<Tensor>>{W, b};
        },

        // forward
        [input, z, W, b, activ](const Tensor& X) {
            *input = X;
            *z = matmul(X, *W) + *b;

            return activ.forward(*z);
        },

        // backward
        [input, z, W, activ](const Tensor& up_grad, std::vector<std::shared_ptr<Tensor>>& grad) {
            Tensor dZ = activ.backward(*z, up_grad);

            // dW = X^T @ dZ
            *grad[0] = matmul(transpose(*input), dZ);

            // db = sum(dZ)
            for (size_t i = 0; i < dZ.shape.back(); ++i) {
                grad[1]->data[i] = 0.0f;

                for (size_t j = 0; j < dZ.shape[0]; ++j)
                    grad[1]->data[i] += dZ({j, i});
            }

            // dX = dZ @ W^T
            return matmul(dZ, transpose(*W));
        }
    );
}

}