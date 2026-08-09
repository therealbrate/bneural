#include "harness.hpp"
#include "util.hpp"

#include <bn/metrics.hpp>
#include <bn/nn.hpp>
#include <bn/optim.hpp>

#include <random>

using namespace bn;
using namespace bn_tests;

static int argmax(const Tensor& row) {
    int best = 0;

    for (size_t i = 1; i < row.size(); ++i)
        if (row.data[i] > row.data[static_cast<size_t>(best)])
            best = static_cast<int>(i);

    return best;
}

static Tensor one_hot(const Tensor& labels, size_t classes) {
    Tensor Y({labels.size(), classes});

    for (size_t i = 0; i < labels.size(); ++i)
        Y.data[i * classes + static_cast<size_t>(labels.data[i])] = 1.0f;

    return Y;
}

TEST(train_multiclass) {
    // three separable 2D gaussian clusters -> one-hot labels
    std::mt19937 rng(42);
    std::normal_distribution<float> dist(0.0f, 0.3f);

    size_t N = 300;
    size_t classes = 3;

    Tensor X({N, 2});
    Tensor labels({N, 1});

    for (size_t i = 0; i < N; ++i) {
        int c = static_cast<int>(i / 100);
        float cx = (c == 0) ? -1.5f : (c == 1 ? 1.5f : 0.0f);
        float cy = (c == 0) ? 0.0f : (c == 1 ? 0.0f : 1.5f);

        X({i, 0}) = cx + dist(rng);
        X({i, 1}) = cy + dist(rng);
        labels({i, 0}) = static_cast<float>(c);
    }

    Tensor Y = one_hot(labels, classes);

    bool ok = false;

    for (int attempt = 0; attempt < 10 && !ok; ++attempt) {
        Sequential model;
        model.add(Dense(8, relu));
        model.add(Dense(classes, linear));

        Optimizer sgd = SGD(0.3f);

        model.fit(X, Y, softmax_cross_entropy, sgd, 3000);

        Tensor pred = model.forward(X);

        int correct = 0;

        for (size_t i = 0; i < N; ++i) {
            Tensor row({classes});

            for (size_t c = 0; c < classes; ++c)
                row.data[c] = pred.data[i * classes + c];

            if (argmax(row) == static_cast<int>(labels.data[i]))
                ++correct;
        }

        if (static_cast<float>(correct) / static_cast<float>(N) >= 0.9f)
            ok = true;
    }

    CHECK(ok);
}

TEST(train_regression_sin) {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    size_t N = 200;

    Tensor X({N, 1});
    Tensor Y({N, 1});

    for (size_t i = 0; i < N; ++i) {
        float x = dist(rng);
        X({i, 0}) = x;
        Y({i, 0}) = std::sin(x);
    }

    bool ok = false;

    for (int attempt = 0; attempt < 5 && !ok; ++attempt) {
        Sequential model;
        model.add(Dense(16, relu));
        model.add(Dense(1, linear));

        Optimizer sgd = SGD(0.2f);

        model.fit(X, Y, mse, sgd, 6000);

        Tensor pred = model.forward(X);

        if (mse.forward(pred, Y) < 0.01f)
            ok = true;
    }

    CHECK(ok);
}
