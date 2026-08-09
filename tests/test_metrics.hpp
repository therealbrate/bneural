#include "harness.hpp"
#include "util.hpp"

#include <bn/metrics.hpp>

using namespace bn;
using namespace bn_tests;

TEST(metric_regression) {
    Tensor pred = vec({2, 3, 4});
    Tensor target = vec({1, 2, 3});

    CHECK_NEAR(mse_metric(pred, target), 1.0f, 1e-6f);
    CHECK_NEAR(mae_metric(pred, target), 1.0f, 1e-6f);
    CHECK_NEAR(rmse_metric(pred, target), 1.0f, 1e-6f);
    CHECK_NEAR(r2_metric(pred, target), -0.5f, 1e-6f);

    // perfect fit -> R2 = 1
    CHECK_NEAR(r2_metric(target, target), 1.0f, 1e-6f);

    // constant target that is exactly predicted -> 1
    CHECK_NEAR(r2_metric(vec({5, 5, 5}), vec({5, 5, 5})), 1.0f, 1e-6f);
}

TEST(metric_classification) {
    Tensor pred = vec({0.9f, 0.1f, 0.8f, 0.4f, 0.6f});
    Tensor target = vec({1, 0, 1, 1, 0});
    // predicted binary: {1,0,1,0,1}; target: {1,0,1,1,0}
    // tp=2 (idx 0,2), fp=1 (idx 4), tn=1 (idx 1), fn=1 (idx 3)

    CHECK_NEAR(accuracy_metric(pred, target), 3.0f / 5.0f, 1e-6f);
    CHECK_NEAR(precision_metric(pred, target), 2.0f / 3.0f, 1e-6f);
    CHECK_NEAR(recall_metric(pred, target), 2.0f / 3.0f, 1e-6f);
    CHECK_NEAR(f1_metric(pred, target), 2.0f / 3.0f, 1e-6f);

    CHECK_NEAR(accuracy_metric(target, target), 1.0f, 1e-6f);
}
