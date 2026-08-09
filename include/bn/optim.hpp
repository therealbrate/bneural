#pragma once
#include <bits/stdc++.h>
#include <cassert>
#include "tensor.hpp"
#include "layer.hpp"

namespace bn {

struct SGD {
    float lr;

    SGD(float lr) {
        this->lr = lr;
    }

    void step(Layer& layer) {
        assert(layer.param.size() == layer.grad.size());

        for (size_t i=0; i<layer.param.size(); ++i) {
            Tensor& param = *layer.param[i];
            Tensor& grad = *layer.grad[i];

            assert(param.shape == grad.shape);

            for (size_t j=0; j<param.size(); ++j)
                param.data[j] -= lr * grad.data[j];
        }
    }
};

}