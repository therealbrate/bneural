#pragma once
#include <cmath>
#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace bn_tests {

struct Runner {
    struct Test {
        std::string name;
        std::function<void()> fn;
    };

    std::vector<Test> tests;
    int checks = 0;
    int failures = 0;

    void add(std::string name, std::function<void()> fn) {
        tests.push_back({std::move(name), std::move(fn)});
    }

    void check(bool cond, const char* expr, const char* file, int line) {
        ++checks;

        if (!cond) {
            ++failures;
            std::cout << "    FAIL " << file << ":" << line << "  " << expr << "\n";
        }
    }

    void near(float a, float b, float tol, const char* expr, const char* file, int line) {
        ++checks;

        if (!(std::abs(a - b) <= tol)) {
            ++failures;
            std::cout << "    FAIL " << file << ":" << line << "  " << expr
                      << "  got " << a << " want " << b << " (tol " << tol << ")\n";
        }
    }

    int run() {
        int passed = 0;

        for (auto& t : tests) {
            int before = failures;

            std::cout << "[ RUN ] " << t.name << "\n";
            t.fn();

            if (failures == before) {
                ++passed;
                std::cout << "[  OK ] " << t.name << "\n";
            } else {
                std::cout << "[ FAIL] " << t.name << "\n";
            }
        }

        std::cout << "\n" << passed << "/" << tests.size() << " tests passed, "
                  << checks << " checks, " << failures << " failures\n";

        return failures == 0 ? 0 : 1;
    }
};

inline Runner& runner() {
    static Runner r;
    return r;
}

}  // namespace bn_tests

#define TEST(name)                                                       \
    static void bn_test_fn_##name();                                     \
    [[maybe_unused]] static bool bn_test_reg_##name = [] {               \
        bn_tests::runner().add(#name, &bn_test_fn_##name);               \
        return true;                                                     \
    }();                                                                 \
    static void bn_test_fn_##name()

#define CHECK(cond) bn_tests::runner().check((cond), #cond, __FILE__, __LINE__)
#define CHECK_NEAR(a, b, tol) \
    bn_tests::runner().near((a), (b), (tol), #a " ~= " #b, __FILE__, __LINE__)
