#pragma once
#include <bits/stdc++.h>
#include <cassert>
#include "tensor.hpp"

namespace bn {

// MSE
float mse(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    float sum = 0.0f;

    for (size_t i=0; i<pred.size(); ++i) {
        float error = pred.data[i] - target.data[i];
        sum += error * error;
    }

    return sum / pred.size();
}

Tensor mse_grad(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    Tensor grad(pred.shape);

    for (size_t i = 0; i < pred.size(); ++i)
        grad.data[i] = 2.0f * (pred.data[i] - target.data[i]) / pred.size();

    return grad;
}

//BCE
float bce(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    float loss = 0.0f;

    for (size_t i=0; i<pred.size(); ++i) {
        float p = std::clamp(pred.data[i], 1e-7f, 1.0f - 1e-7f);
        loss -= target.data[i] * std::log(p) + (1.0f - target.data[i]) * std::log(1.0f - p);
    }

    return loss / pred.size();
}

Tensor bce_grad(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    Tensor grad(pred.shape);

    for (size_t i = 0; i < pred.size(); ++i) {
        float p = std::clamp(pred.data[i], 1e-7f, 1.0f - 1e-7f);

        grad.data[i] = (p - target.data[i]) / (p * (1.0f - p)) / pred.size();
    }

    return grad;
}

//CE
float cross_entropy(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);
    assert(pred.ndim() >= 1);

    size_t classes = pred.shape.back();
    size_t rows = pred.size() / classes;

    float loss = 0.0f;

    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * classes;

        for (size_t i = 0; i < classes; ++i) {
            size_t idx = start + i;

            float p = std::clamp(pred.data[idx], 1e-7f, 1.0f - 1e-7f);
            loss -= target.data[idx] * std::log(p);
        }
    }

    return loss / rows;
}

Tensor cross_entropy_grad(const Tensor& pred,const Tensor& target) {
    assert(pred.shape == target.shape);
    assert(pred.ndim() >= 1);

    size_t classes = pred.shape.back();
    size_t rows = pred.size() / classes;

    Tensor grad(pred.shape);

    for (size_t i = 0; i < pred.size(); ++i) {
        float p = std::clamp(pred.data[i], 1e-7f, 1.0f - 1e-7f);

        grad.data[i] = -target.data[i] / p / rows;
    }

    return grad;
}

//optimize softmax + cross entropy for output
float softmax_cross_entropy(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);
    assert(pred.ndim() >= 1);

    size_t classes = pred.shape.back();
    size_t rows = pred.size() / classes;

    float loss = 0.0f;

    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * classes;
        size_t end = start + classes;

        float mx = pred.data[start];
        for (size_t i=start+1; i<end; ++i)
            mx = std::max(mx, pred.data[i]);

        float sum_exp = 0.0f;
        for (size_t i=start; i<end; ++i)
            sum_exp += std::exp(pred.data[i] - mx);
        float log_sum_exp = mx + std::log(sum_exp);

        for (size_t i=start; i<end; ++i)
            loss -= target.data[i] * pred.data[i];

        loss += log_sum_exp;
    }

    return loss / rows;
}

Tensor softmax_cross_entropy_grad(const Tensor& logits,const Tensor& target) {
    assert(logits.shape == target.shape);
    assert(logits.ndim() >= 1);

    size_t classes = logits.shape.back();
    size_t rows = logits.size() / classes;

    Tensor grad(logits.shape);

    for (size_t row = 0; row < rows; ++row) {
        size_t start = row * classes;
        size_t end = start + classes;

        float mx = logits.data[start];

        for (size_t i = start + 1; i < end; ++i)
            mx = std::max(mx, logits.data[i]);

        float sum_exp = 0.0f;

        for (size_t i = start; i < end; ++i) {
            grad.data[i] = std::exp(logits.data[i] - mx);

            sum_exp += grad.data[i];
        }

        // grad =  (p - y)/N
        for (size_t i = start; i < end; ++i)
            grad.data[i] = (grad.data[i] / sum_exp - target.data[i]) / rows;
    }

    return grad;
}

}