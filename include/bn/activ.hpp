#pragma once
#include <bits/stdc++.h>
#include "tensor.hpp"
#include "ops.hpp"

namespace bn {

Tensor linear_fn(const Tensor& a) {
    return a;
}

Tensor linear_back_fn(const Tensor& x, const Tensor& up_grad) {
    return up_grad;
}

float sigmoid_scalar(float x) {
    if (x > 0) return 1 / (1 + std::exp(-x));

    float e = std::exp(x);
    return e / (1 + e);
}

Tensor sigmoid_fn(const Tensor& a) {
    Tensor res(a.shape);

    for (size_t i = 0; i < a.size(); ++i)
        res.data[i] = sigmoid_scalar(a.data[i]);

    return res;
}

Tensor sigmoid_back_fn(const Tensor& x,const Tensor& up_grad) {
    Tensor s = sigmoid_fn(x);
    return s * (1.0f + (s * 1.0f)) * up_grad;
}

float relu_scalar(float x) {
    return (x > 0) ? x : 0;
}

Tensor relu_fn(const Tensor& a) {
    Tensor res(a.shape);

    for (size_t i = 0; i < a.size(); ++i)
        res.data[i] = relu_scalar(a.data[i]);

    return res;
}

Tensor relu_back_fn(const Tensor& x,const Tensor& up_grad) {
    Tensor res(x.shape);

    for (size_t i = 0; i < x.size(); ++i)
        res.data[i] = (x.data[i] > 0) ? up_grad.data[i] : 0.0f;

    return res;
}

Tensor softmax_fn(const Tensor& x) {
    Tensor result(x.shape);

    size_t classes = x.shape.back();
    size_t rows = x.size() / classes;

    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * classes;
        size_t end = start + classes;

        float max_val = x.data[start];

        for (size_t i = start + 1; i < end; ++i)
            max_val = std::max(max_val, x.data[i]);

        float sum = 0.0f;

        for (size_t i = start; i < end; ++i) {
            result.data[i] = std::exp(x.data[i] - max_val);

            sum += result.data[i];
        }

        for (size_t i = start; i < end; ++i)
            result.data[i] /= sum;
    }

    return result;
}

Tensor softmax_back_fn(const Tensor& x,const Tensor& up_grad) {
    Tensor s = softmax_fn(x);
    Tensor res(x.shape);

    size_t classes = x.shape.back();
    size_t rows = x.size() / classes;

    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * classes;
        size_t end = start + classes;

        float sum = 0.0f;

        for (size_t i = start; i < end; ++i)
            sum += up_grad.data[i] * s.data[i];

        for (size_t i = start; i < end; ++i)
            res.data[i] = s.data[i] * (up_grad.data[i] - sum);
    }

    return res;
}

struct Activation {
    std::function<Tensor(const Tensor&)> forward;
    std::function<Tensor(const Tensor&, const Tensor&)> backward;

    Activation(
        std::function<Tensor(const Tensor&)> f,
        std::function<Tensor(const Tensor&, const Tensor&)> b
    ) {
        this->forward = f;
        this->backward = b;
    }
};

Activation linear(linear_fn, linear_back_fn);

Activation sigmoid(sigmoid_fn, sigmoid_back_fn);

Activation relu(relu_fn, relu_back_fn);

Activation softmax(softmax_fn, softmax_back_fn);

}