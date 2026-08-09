#include "harness.hpp"
#include "util.hpp"

#include <bn/loss.hpp>

#include <functional>

using namespace bn;
using namespace bn_tests;

static float bce_ref(const Tensor& p, const Tensor& t) {
    float loss = 0;

    for (size_t i = 0; i < p.size(); ++i) {
        float q = std::clamp(p.data[i], 1e-7f, 1.0f - 1e-7f);
        loss -= t.data[i] * std::log(q) + (1.0f - t.data[i]) * std::log(1.0f - q);
    }

    return loss / static_cast<float>(p.size());
}

static float ce_ref(const Tensor& p, const Tensor& t) {
    size_t classes = p.shape.back();
    size_t rows = p.size() / classes;
    float loss = 0;

    for (size_t row = 0; row < rows; ++row)
        for (size_t i = 0; i < classes; ++i) {
            size_t idx = row * classes + i;
            float q = std::clamp(p.data[idx], 1e-7f, 1.0f - 1e-7f);
            loss -= t.data[idx] * std::log(q);
        }

    return loss / static_cast<float>(rows);
}

static float sce_ref(const Tensor& p, const Tensor& t) {
    size_t classes = p.shape.back();
    size_t rows = p.size() / classes;
    float loss = 0;

    for (size_t row = 0; row < rows; ++row) {
        size_t s = row * classes;
        float mx = p.data[s];

        for (size_t i = s + 1; i < s + classes; ++i)
            mx = std::max(mx, p.data[i]);

        float se = 0;

        for (size_t i = s; i < s + classes; ++i)
            se += std::exp(p.data[i] - mx);

        float lse = mx + std::log(se);

        for (size_t i = s; i < s + classes; ++i)
            loss -= t.data[i] * p.data[i];

        loss += lse;
    }

    return loss / static_cast<float>(rows);
}

// numeric gradient of f w.r.t. element idx (equivalent to up_grad = ones)
static float num_grad(std::function<float(const Tensor&, const Tensor&)> f,
                      const Tensor& p, const Tensor& t, size_t idx, float eps = 1e-3f) {
    Tensor pp = p, pm = p;
    pp.data[idx] += eps;
    pm.data[idx] -= eps;

    return (f(pp, t) - f(pm, t)) / (2 * eps);
}

static void grad_check(std::function<float(const Tensor&, const Tensor&)> f,
                       std::function<Tensor(const Tensor&, const Tensor&)> df,
                       const Tensor& p, const Tensor& t) {
    Tensor g = df(p, t);

    for (size_t i = 0; i < p.size(); ++i)
        CHECK_NEAR(g.data[i], num_grad(f, p, t, i), 1e-3f);
}

TEST(loss_mse) {
    Tensor pred = vec({2, 3, 4});
    Tensor target = vec({1, 2, 3});

    CHECK_NEAR(mse.forward(pred, target), 1.0f, 1e-6f);
    CHECK(tensor_near(mse.backward(pred, target), vec({2.0f / 3, 2.0f / 3, 2.0f / 3}), 1e-6f));
}

TEST(loss_bce) {
    Tensor pred = vec({0.9f, 0.2f, 0.7f, 0.4f});
    Tensor target = vec({1, 0, 1, 0});

    CHECK_NEAR(bce.forward(pred, target), bce_ref(pred, target), 1e-6f);
    grad_check(bce_fn, bce_back_fn, pred, target);
}

TEST(loss_cross_entropy) {
    Tensor pred = mat({{0.9f, 0.1f}, {0.2f, 0.8f}});
    Tensor target = mat({{1, 0}, {0, 1}});

    CHECK_NEAR(cross_entropy.forward(pred, target), ce_ref(pred, target), 1e-6f);
    grad_check(cross_entropy_fn, cross_entropy_back_fn, pred, target);
}

TEST(loss_softmax_cross_entropy) {
    Tensor logits = mat({{1.0f, 2.0f}, {0.5f, -0.5f}, {3.0f, 1.0f}});
    Tensor target = mat({{1, 0}, {0, 1}, {1, 0}});

    CHECK_NEAR(softmax_cross_entropy.forward(logits, target), sce_ref(logits, target), 1e-6f);
    grad_check(softmax_cross_entropy_fn, softmax_cross_entropy_back_fn, logits, target);

    // single-row case: gradient is softmax(logits) - target
    Tensor one = mat({{1.0f, 2.0f}});
    Tensor t1 = mat({{1, 0}});
    CHECK(tensor_near(softmax_cross_entropy_back_fn(one, t1), softmax_fn(one) - t1, 1e-6f));
}
