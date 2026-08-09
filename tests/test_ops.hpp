#include "harness.hpp"
#include "util.hpp"

#include <bn/ops.hpp>

#include <random>

using namespace bn;
using namespace bn_tests;

TEST(ops_elementwise_arith) {
    Tensor a = vec({1, 2, 3});
    Tensor b = vec({4, 5, 6});

    CHECK(tensor_near(a + b, vec({5, 7, 9})));
    CHECK(tensor_near(a - b, vec({-3, -3, -3})));
    CHECK(tensor_near(a * b, vec({4, 10, 18})));
    CHECK(tensor_near(b / a, vec({4, 2.5f, 2})));
}

TEST(ops_scalar_arith) {
    Tensor a = vec({1, 2, 3});

    CHECK(tensor_near(a + 2.0f, vec({3, 4, 5})));
    CHECK(tensor_near(2.0f - a, vec({1, 0, -1})));
    CHECK(tensor_near(a * 3.0f, vec({3, 6, 9})));
    CHECK(tensor_near(12.0f / a, vec({12, 6, 4})));
}

TEST(ops_unary) {
    CHECK(tensor_near(ops::square(vec({1, -2, 3})), vec({1, 4, 9})));
    CHECK(tensor_near(ops::abs(vec({-1, 2, -3})), vec({1, 2, 3})));
    CHECK(tensor_near(ops::sqrt(vec({1, 4, 9})), vec({1, 2, 3})));
    CHECK(tensor_near(ops::exp(vec({0, 1})), vec({1.0f, std::exp(1.0f)})));
    CHECK(tensor_near(ops::log(vec({1.0f, std::exp(1.0f)})), vec({0, 1})));
}

TEST(ops_matmul_values) {
    Tensor r = ops::matmul(mat({{1, 2, 3}, {4, 5, 6}}), mat({{7, 8}, {9, 10}, {11, 12}}));

    CHECK(r.shape == (std::vector<size_t>{2, 2}));
    CHECK(tensor_near(r, mat({{58, 64}, {139, 154}})));

    CHECK(tensor_near(ops::transpose(mat({{1, 2, 3}, {4, 5, 6}})), mat({{1, 4}, {2, 5}, {3, 6}})));
}

TEST(ops_matmul_random) {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    Tensor A({4, 3});
    Tensor B({3, 5});

    for (float& x : A.data) x = dist(rng);
    for (float& x : B.data) x = dist(rng);

    CHECK(tensor_near(ops::matmul(A, B), matmul_ref(A, B)));
}

TEST(ops_reductions) {
    Tensor a = vec({1, 2, 3, 4});

    CHECK_NEAR(ops::sum(a), 10.0f, 1e-6f);
    CHECK_NEAR(ops::mean(a), 2.5f, 1e-6f);
    CHECK_NEAR(ops::var(a), 1.25f, 1e-6f);
    CHECK_NEAR(ops::stddev(a), std::sqrt(1.25f), 1e-6f);
}

TEST(ops_reduce_axis) {
    Tensor t = mat({{1, 2, 3}, {4, 5, 6}});

    Tensor s0 = ops::reduce_sum(t, 0);
    CHECK(s0.shape == (std::vector<size_t>{3}));
    CHECK(tensor_near(s0, vec({5, 7, 9})));

    Tensor s1 = ops::reduce_sum(t, 1);
    CHECK(s1.shape == (std::vector<size_t>{2}));
    CHECK(tensor_near(s1, vec({6, 15})));

    Tensor k = ops::reduce_sum(t, 1, true);
    CHECK(k.shape == (std::vector<size_t>{2, 1}));
    CHECK_NEAR(k({0, 0}), 6.0f, 1e-6f);
    CHECK_NEAR(k({1, 0}), 15.0f, 1e-6f);

    CHECK(tensor_near(ops::reduce_mean(t, 0), vec({2.5f, 3.5f, 4.5f})));

    Tensor mx = ops::reduce_max(t, 1, true);
    CHECK(mx.shape == (std::vector<size_t>{2, 1}));
    CHECK_NEAR(mx({0, 0}), 3.0f, 1e-6f);
    CHECK_NEAR(mx({1, 0}), 6.0f, 1e-6f);
}

TEST(ops_broadcast_2d) {
    Tensor t = mat({{1, 2, 3}, {4, 5, 6}});

    // row vector onto a matrix
    CHECK(tensor_near(t + vec({10, 20, 30}), mat({{11, 22, 33}, {14, 25, 36}})));

    // column vector onto a matrix
    CHECK(tensor_near(t + mat({{100}, {200}}), mat({{101, 102, 103}, {204, 205, 206}})));

    // outer product via {3,1} * {1,4}
    CHECK(tensor_near(mat({{1}, {2}, {3}}) * mat({{1, 2, 3, 4}}),
                      mat({{1, 2, 3, 4}, {2, 4, 6, 8}, {3, 6, 9, 12}})));
}

TEST(ops_broadcast_3d) {
    Tensor a({2, 1, 4});
    Tensor b({3, 4});

    for (size_t i = 0; i < a.size(); ++i) a.data[i] = static_cast<float>(i) + 1.0f;
    for (size_t i = 0; i < b.size(); ++i) b.data[i] = 10.0f + static_cast<float>(i);

    Tensor r = a + b;

    CHECK(r.shape == (std::vector<size_t>{2, 3, 4}));
    CHECK_NEAR(r({1, 2, 3}), 29.0f, 1e-6f);
    CHECK_NEAR(r({0, 1, 0}), 15.0f, 1e-6f);
    CHECK_NEAR(r({0, 0, 3}), 17.0f, 1e-6f);
    CHECK_NEAR(r({1, 1, 2}), 23.0f, 1e-6f);
}
