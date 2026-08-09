#include "harness.hpp"
#include "util.hpp"

#include <bn/activ.hpp>

#include <functional>

using namespace bn;
using namespace bn_tests;

// numeric gradient of "sum of forward outputs" w.r.t. element idx;
// matches backward(x, ones) when up_grad = ones
static float num_grad_sum(const Tensor& x, const Activation& a, size_t idx, float eps = 1e-3f) {
    Tensor xp = x, xm = x;
    xp.data[idx] += eps;
    xm.data[idx] -= eps;

    Tensor fp = a.forward(xp);
    Tensor fm = a.forward(xm);

    float sum = 0;

    for (size_t i = 0; i < x.size(); ++i)
        sum += fp.data[i] - fm.data[i];

    return sum / (2 * eps);
}

static Tensor ones_like(const Tensor& x) {
    Tensor o(x.shape);
    for (float& v : o.data) v = 1.0f;
    return o;
}

static void backward_fd_check(const Activation& a, const Tensor& x) {
    Tensor g = a.backward(x, ones_like(x));

    for (size_t i = 0; i < x.size(); ++i)
        CHECK_NEAR(g.data[i], num_grad_sum(x, a, i), 1e-3f);
}

TEST(activ_linear) {
    Tensor x = vec({1, -2, 3});

    CHECK(tensor_near(linear.forward(x), x));
    CHECK(tensor_near(linear.backward(x, vec({1, 1, 1})), vec({1, 1, 1})));
}

TEST(activ_sigmoid_values) {
    CHECK_NEAR(sigmoid.forward(vec({0}))({0}), 0.5f, 1e-6f);
    CHECK_NEAR(sigmoid.forward(vec({1}))({0}), 0.7310585786f, 1e-6f);
    CHECK_NEAR(sigmoid.forward(vec({-2}))({0}), 0.1192029220f, 1e-6f);

    // d(sigmoid)/dx = s(1-s)
    Tensor x = vec({0.3f, -1.2f});
    Tensor s = sigmoid.forward(x);

    CHECK(tensor_near(sigmoid.backward(x, vec({1, 1})), s * (1.0f - s)));
}

TEST(activ_relu_values) {
    CHECK(tensor_near(relu.forward(vec({2, -3, 0.5f})), vec({2, 0, 0.5f})));

    // up_grad passes through only where x > 0
    CHECK(tensor_near(relu.backward(vec({2, -3, 0.5f}), vec({10, 10, 10})), vec({10, 0, 10})));
}

TEST(activ_softmax_values) {
    Tensor p = softmax.forward(vec({1, 2, 3}));

    float sum = 0;
    for (float v : p.data) sum += v;

    CHECK_NEAR(sum, 1.0f, 1e-6f);
    CHECK_NEAR(p({0}), 0.0900305732f, 1e-6f);
    CHECK_NEAR(p({1}), 0.2447284711f, 1e-6f);
    CHECK_NEAR(p({2}), 0.6652409558f, 1e-6f);

    // 2D input: every row is a valid distribution
    Tensor rows = softmax.forward(mat({{0, 0, 0}, {1, 1, 1}}));
    CHECK_NEAR(rows({0, 0}) + rows({0, 1}) + rows({0, 2}), 1.0f, 1e-6f);
    CHECK_NEAR(rows({1, 0}) + rows({1, 1}) + rows({1, 2}), 1.0f, 1e-6f);
}

TEST(activ_backward_finite_difference) {
    backward_fd_check(sigmoid, vec({0.5f, -1.0f, 2.0f}));
    backward_fd_check(relu, vec({1.5f, -0.5f, 0.2f}));
    backward_fd_check(softmax, vec({1.0f, 2.0f, 0.5f, -1.0f}));
}
