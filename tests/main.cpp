#include "harness.hpp"

#include "test_ops.hpp"
#include "test_activ.hpp"
#include "test_loss.hpp"
#include "test_metrics.hpp"
#include "test_nn.hpp"
#include "test_optim.hpp"
#include "test_train.hpp"

int main() {
    return bn_tests::runner().run();
}
