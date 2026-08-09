#include "harness.hpp"
#include "util.hpp"

#include <bn/metrics.hpp>
#include <bn/nn.hpp>
#include <bn/optim.hpp>

using namespace bn;
using namespace bn_tests;

TEST(nn_dense_shapes) {
    Sequential model;
    model.add(Dense(3, relu));
    model.add(Dense(1, linear));

    Tensor X = mat({{1, 2}, {3, 4}, {5, 6}, {7, 8}});
    Tensor out = model.forward(X);

    CHECK(out.shape == (std::vector<size_t>{4, 1}));

    // layer 0 params: {2,3} weight + {3} bias
    CHECK(model.layers[0].param.size() == 2);
    CHECK(model.layers[0].param[0]->shape == (std::vector<size_t>{2, 3}));
    CHECK(model.layers[0].param[1]->shape == (std::vector<size_t>{3}));

    // backward returns a gradient for every param, each matching its param's shape
    Tensor Y = mat({{1}, {0}, {1}, {0}});
    Tensor up = mse.backward(out, Y);
    GradList grads = model.backward(up);

    CHECK(grads.size() == 4);
    for (auto& [param, grad] : grads)
        CHECK(param->shape == grad.shape);
}

static float net_loss(Sequential& model, const Tensor& X, const Tensor& Y) {
    Tensor pred = model.forward(X);
    return mse.forward(pred, Y);
}

// Compare every analytic gradient from backprop against a numeric
// central-difference gradient computed through the whole network.
static void net_grad_check(Sequential& model, const Tensor& X, const Tensor& Y,
                           float eps = 1e-3f, float tol = 1e-3f) {
    Tensor pred = model.forward(X);
    GradList grads = model.backward(mse.backward(pred, Y));

    for (auto& [param, grad] : grads) {
        for (size_t i = 0; i < param->size(); ++i) {
            float orig = param->data[i];

            param->data[i] = orig + eps;
            float loss_p = net_loss(model, X, Y);

            param->data[i] = orig - eps;
            float loss_m = net_loss(model, X, Y);

            param->data[i] = orig;

            CHECK_NEAR(grad.data[i], (loss_p - loss_m) / (2 * eps), tol);
        }
    }
}

TEST(nn_net_gradient) {
    Sequential model;
    model.add(Dense(2, sigmoid));
    model.add(Dense(1, linear));

    Tensor X = mat({{0.1f, 0.2f}, {0.3f, -0.4f}, {-0.5f, 0.6f}});
    Tensor Y = mat({{0.9f}, {-0.7f}, {0.2f}});

    net_grad_check(model, X, Y);
}

TEST(nn_xor_train) {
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

    // Xavier init is random (no seed) and ReLU nets can land in a local
    // minimum, so retry a few inits before declaring failure.
    for (int attempt = 0; attempt < 10 && !ok; ++attempt) {
        Sequential model;
        model.add(Dense(8, relu));
        model.add(Dense(1, sigmoid));

        Optimizer sgd = SGD(0.5f);

        model.fit(X, Y, mse, sgd, 5000);

        float acc = accuracy_metric(model.forward(X), Y);
        if (acc >= 0.99f) ok = true;
    }

    CHECK(ok);
}
