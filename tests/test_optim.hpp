#include "harness.hpp"
#include "util.hpp"

#include <bn/metrics.hpp>
#include <bn/nn.hpp>
#include <bn/optim.hpp>

using namespace bn;
using namespace bn_tests;

TEST(optim_adam_first_step) {
    Sequential model;
    model.add(Dense(1, linear));

    Tensor X = mat({{2.0f}});
    Tensor Y = mat({{4.0f}});

    Tensor pred = model.forward(X);
    GradList grads = model.backward(mse.backward(pred, Y));

    // snapshot the params before stepping
    std::vector<Tensor> before;
    for (auto& [param, grad] : grads)
        before.push_back(*param);

    Optimizer adam = Adam(0.1f);
    adam.step(grads);

    // at t=1, Adam's bias correction cancels, so the update is exactly
    // p -= lr * g / (|g| + eps)
    for (size_t i = 0; i < grads.size(); ++i) {
        Tensor& p = *grads[i].first;
        Tensor& g = grads[i].second;

        for (size_t j = 0; j < p.size(); ++j) {
            float gv = g.data[j];
            float expected = before[i].data[j] - 0.1f * gv / (std::abs(gv) + 1e-8f);

            CHECK_NEAR(p.data[j], expected, 1e-6f);
        }
    }
}

TEST(optim_adam_train_xor) {
    Tensor X({4, 2});
    Tensor Y({4, 1});

    float xs[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    float ys[4] = {0, 1, 1, 0};

    for (size_t i = 0; i < 4; ++i) {
        X({i, 0}) = xs[i][0];
        X({i, 1}) = xs[i][1];
        Y({i, 0}) = ys[i];
    }

    bool ok = false;

    for (int attempt = 0; attempt < 10 && !ok; ++attempt) {
        Sequential model;
        model.add(Dense(8, relu));
        model.add(Dense(1, sigmoid));

        Optimizer adam = Adam(0.1f);

        model.fit(X, Y, mse, adam, 3000);

        if (accuracy_metric(model.forward(X), Y) >= 0.99f)
            ok = true;
    }

    CHECK(ok);
}
