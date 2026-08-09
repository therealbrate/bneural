#pragma once
#include <bits/stdc++.h>
#include <cassert>
#include "loss.hpp"
#include "ops.hpp"
#include "tensor.hpp"

namespace bn {

using Metric = std::function<float(const Tensor&, const Tensor&)>;

// regression metrics

float mse_metric(const Tensor& pred, const Tensor& target) {
    return mse.forward(pred, target);
}

float mae_metric(const Tensor& pred, const Tensor& target) {
    return ops::mean(ops::abs(pred - target));
}

float rmse_metric(const Tensor& pred, const Tensor& target) {
    return std::sqrt(mse_metric(pred, target));
}

float r2_metric(const Tensor& pred, const Tensor& target) {
    float mean_t = ops::mean(target);
    float ss_res = ops::sum(ops::square(pred - target));
    float ss_tot = ops::sum(ops::square(target - mean_t));

    if (ss_tot == 0.0f)
        return (ss_res == 0.0f) ? 1.0f : 0.0f;

    return 1.0f - ss_res / ss_tot;
}

// classification metrics (pred thresholded at 0.5, target is binary)

float accuracy_metric(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    size_t correct = 0;

    for (size_t i = 0; i < pred.size(); ++i)
        correct += ((pred.data[i] >= 0.5f) == (target.data[i] >= 0.5f));

    return static_cast<float>(correct) / static_cast<float>(pred.size());
}

float precision_metric(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    size_t tp = 0, fp = 0;

    for (size_t i = 0; i < pred.size(); ++i) {
        bool p = pred.data[i] >= 0.5f;
        bool t = target.data[i] >= 0.5f;

        tp += p && t;
        fp += p && !t;
    }

    return (tp + fp == 0) ? 0.0f : static_cast<float>(tp) / static_cast<float>(tp + fp);
}

float recall_metric(const Tensor& pred, const Tensor& target) {
    assert(pred.shape == target.shape);

    size_t tp = 0, fn = 0;

    for (size_t i = 0; i < pred.size(); ++i) {
        bool p = pred.data[i] >= 0.5f;
        bool t = target.data[i] >= 0.5f;

        tp += p && t;
        fn += !p && t;
    }

    return (tp + fn == 0) ? 0.0f : static_cast<float>(tp) / static_cast<float>(tp + fn);
}

float f1_metric(const Tensor& pred, const Tensor& target) {
    float p = precision_metric(pred, target);
    float r = recall_metric(pred, target);

    return (p + r == 0.0f) ? 0.0f : 2.0f * p * r / (p + r);
}

}
