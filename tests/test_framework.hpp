#pragma once

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ozaki_test {

struct TestCase {
    std::string suite;
    std::string name;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> tests;
    return tests;
}

struct Registrar {
    Registrar(const char* suite, const char* name, std::function<void()> fn) {
        registry().push_back({suite, name, std::move(fn)});
    }
};

struct TestFailure : public std::runtime_error {
    explicit TestFailure(const std::string& msg) : std::runtime_error(msg) {}
};

inline int& current_failures() {
    static int f = 0;
    return f;
}

inline void report_failure(const char* file, int line, const std::string& msg, bool fatal) {
    ++current_failures();
    std::cerr << "  [FAIL] " << file << ":" << line << ": " << msg << "\n";
    if (fatal) {
        throw TestFailure(msg);
    }
}

inline int run_all_tests(int argc, char** argv) {
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--filter" && i + 1 < argc) {
            filter = argv[++i];
        } else if (arg.rfind("--filter=", 0) == 0) {
            filter = arg.substr(9);
        }
    }

    int passed = 0;
    int failed = 0;
    int skipped = 0;
    const auto t_start = std::chrono::steady_clock::now();

    for (const auto& tc : registry()) {
        std::string full_name = tc.suite + "." + tc.name;
        if (!filter.empty() && full_name.find(filter) == std::string::npos) {
            ++skipped;
            continue;
        }
        current_failures() = 0;
        const auto t0 = std::chrono::steady_clock::now();
        std::cout << "[ RUN  ] " << full_name << std::flush;
        try {
            tc.fn();
        } catch (const TestFailure&) {
            // Already logged
        } catch (const std::exception& ex) {
            ++current_failures();
            std::cerr << "\n  [EXCP] Unhandled exception: " << ex.what() << "\n";
        } catch (...) {
            ++current_failures();
            std::cerr << "\n  [EXCP] Unknown exception\n";
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (current_failures() == 0) {
            ++passed;
            std::cout << "  -> OK (" << ms << " ms)\n";
        } else {
            ++failed;
            std::cout << "  -> FAILED (" << ms << " ms)\n";
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    const double total_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    std::cout << "========================================\n"
              << "Passed: " << passed << ", Failed: " << failed
              << ", Skipped: " << skipped << " (" << total_ms << " ms)\n";
    return failed == 0 ? 0 : 1;
}

} // namespace ozaki_test

#define OZAKI_TEST(suite, name)                                                           \
    static void ozaki_test_fn_##suite##_##name();                                         \
    static ::ozaki_test::Registrar ozaki_test_reg_##suite##_##name(                       \
        #suite, #name, &ozaki_test_fn_##suite##_##name);                                  \
    static void ozaki_test_fn_##suite##_##name()

#define OZAKI_CHECK_IMPL(cond, expr_str, fatal)                                           \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            ::ozaki_test::report_failure(__FILE__, __LINE__, expr_str, (fatal));          \
        }                                                                                 \
    } while (0)

#define OZAKI_CMP_IMPL(a, b, op, fatal)                                                   \
    do {                                                                                  \
        const auto& _a = (a);                                                             \
        const auto& _b = (b);                                                             \
        if (!(_a op _b)) {                                                                \
            std::ostringstream _oss;                                                      \
            _oss << "Expected (" << #a << " " #op " " << #b << "), got ("                 \
                 << _a << " vs " << _b << ")";                                            \
            ::ozaki_test::report_failure(__FILE__, __LINE__, _oss.str(), (fatal));        \
        }                                                                                 \
    } while (0)

#define EXPECT_TRUE(cond)  OZAKI_CHECK_IMPL((cond), "Expected true: " #cond, false)
#define EXPECT_FALSE(cond) OZAKI_CHECK_IMPL(!(cond), "Expected false: " #cond, false)
#define ASSERT_TRUE(cond)  OZAKI_CHECK_IMPL((cond), "Expected true: " #cond, true)
#define ASSERT_FALSE(cond) OZAKI_CHECK_IMPL(!(cond), "Expected false: " #cond, true)

#define EXPECT_EQ(a, b) OZAKI_CMP_IMPL((a), (b), ==, false)
#define EXPECT_NE(a, b) OZAKI_CMP_IMPL((a), (b), !=, false)
#define EXPECT_LT(a, b) OZAKI_CMP_IMPL((a), (b), <,  false)
#define EXPECT_LE(a, b) OZAKI_CMP_IMPL((a), (b), <=, false)
#define EXPECT_GT(a, b) OZAKI_CMP_IMPL((a), (b), >,  false)
#define EXPECT_GE(a, b) OZAKI_CMP_IMPL((a), (b), >=, false)

#define ASSERT_EQ(a, b) OZAKI_CMP_IMPL((a), (b), ==, true)
#define ASSERT_NE(a, b) OZAKI_CMP_IMPL((a), (b), !=, true)
#define ASSERT_LT(a, b) OZAKI_CMP_IMPL((a), (b), <,  true)
#define ASSERT_LE(a, b) OZAKI_CMP_IMPL((a), (b), <=, true)
#define ASSERT_GT(a, b) OZAKI_CMP_IMPL((a), (b), >,  true)
#define ASSERT_GE(a, b) OZAKI_CMP_IMPL((a), (b), >=, true)

#define EXPECT_NEAR(a, b, tol)                                                            \
    do {                                                                                  \
        const double _a = static_cast<double>(a);                                         \
        const double _b = static_cast<double>(b);                                         \
        const double _t = static_cast<double>(tol);                                       \
        if (!(std::fabs(_a - _b) <= _t)) {                                                \
            std::ostringstream _oss;                                                      \
            _oss << "Expected |" << #a << " - " << #b << "| <= " << _t                    \
                 << ", got |" << _a << " - " << _b << "| = " << std::fabs(_a - _b);       \
            ::ozaki_test::report_failure(__FILE__, __LINE__, _oss.str(), false);          \
        }                                                                                 \
    } while (0)

#define OZAKI_TEST_MAIN()                                                                 \
    int main(int argc, char** argv) {                                                     \
        return ::ozaki_test::run_all_tests(argc, argv);                                   \
    }
