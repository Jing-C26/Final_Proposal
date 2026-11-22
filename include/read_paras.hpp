#pragma once

#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <map>
#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <vector>
#include <memory>
#include <utility>
#include <stdexcept>
#include <cctype>

/**
 * @file read_paras.hpp
 * @author Jingheng Chai
 * @brief A lightweight, type-safe configuration file parser for C++17.
 * @version 1.0.2
 * @date 2026-02-11
 * @note Last updated: 2026-10-05.
 *
 * @details
 * This header provides a simple configuration file parser based on
 * "key = value" pairs. It is designed for small-to-medium scale projects
 * where clarity, robustness, and type safety are preferred over
 * extreme performance or feature completeness.
 *
 * The parser is intended to be constructed and used once during the
 * initialization phase of an application.
 *
 * ----------------------------------------------------------------------
 * Configuration File Format
 * ----------------------------------------------------------------------
 *
 * Each non-empty line follows the form:
 *
 *     key = value
 *
 * - Leading and trailing whitespace is ignored.
 * - Duplicate keys are allowed; the last occurrence takes precedence.
 * - Lines without an '=' character are ignored.
 * - Keys are case-sensitive; section headings do not qualify key names.
 * - A UTF-8 BOM on the first line is removed.
 * - Lines beginning with ';' after trimming are skipped.
 *
 * Comments are supported in two styles:
 *
 *     # shell-style comment
 *     // C++-style comment
 *
 * Comments may appear at the beginning or end of a line.
 *
 * ----------------------------------------------------------------------
 * Public API Overview
 * ----------------------------------------------------------------------
 *
 * Value retrieval uses assignment-based APIs: getTo(), getOrDerived(),
 * and getToIfRequired(). The value-returning get() helper remains private.
 * contains() checks key presence without parsing; lower() normalizes option
 * text without changing stored keys or values. check() and error() report
 * application-defined validation failures with filename/key/value context.
 * Several parsers may share a ParameterErrors collector to report failures
 * together after all input files have been checked.
 *
 * ----------------------------------------------------------------------
 * Usage Examples
 * ----------------------------------------------------------------------
 *
 * Example configuration file (parameters.in):
 *
 *     [Test parameters 1]
 *     set_bool  = yes
 *     set_bool2 = 0
 *     int1      = 42
 *     int2      = 1.0e3
 *     double1   = 3.14
 *     double2   = 2.718
 *
 *     [Test parameters 2]
 *     dx        = 10
 *     velocity  = 1e-3
 *
 *     [Test parameters 3]
 *     ids       = [1, 2, 4]
 *     arr       = 1.0, 2.0, 4.0
 *
 * ----------------------------------------------------------------------
 * Basic scalar access
 * ----------------------------------------------------------------------
 *
 *     ConfigParser cfg("parameters.in");
 *
 *     bool flag1, flag2;
 *     int i1;
 *     unsigned long long i2;
 *     double d1, d2;
 *
 *     cfg.getTo(flag1, "set_bool");
 *     cfg.getTo(flag2, "set_bool2");
 *     cfg.getTo(i1,    "int1");
 *     cfg.getTo(i2,    "int2");
 *     cfg.getTo(d1,    "double1");
 *     cfg.getTo(d2,    "double2");
 *
 * If a key is missing or parsing fails, a default value may be provided:
 *
 *     int i3;
 *     cfg.getTo(i3, "no_int", 4);
 *
 * ----------------------------------------------------------------------
 * Derived parameters
 * ----------------------------------------------------------------------
 *
 * Some parameters may be omitted from the configuration file and derived
 * from others when absent.
 *
 *     int dx, dy;
 *     cfg.getTo(dx, "dx");
 *     cfg.getOrDerived(dy, "dy", dx, "isotropic grid");
 *
 *     double v, dt;
 *     cfg.getTo(v, "velocity");
 *     cfg.getOrDerived(dt, "dt", dx / v, "derived from dx / v");
 *
 * If "dy" exists in the configuration file, it is used directly.
 * Otherwise, dy is assigned dx and the derivation is logged.
 *
 * Note:
 * - The value overload accepts copyable values, including std::vector.
 * - Use the fixed-size vector overload when an exact length is required.
 * - Owning pointer types should be derived explicitly at the call site.
 *
 * ----------------------------------------------------------------------
 * Vector access
 * ----------------------------------------------------------------------
 *
 *     std::vector<double> ids;
 *     cfg.getTo(ids, "ids", std::vector<double>{1.0, 2.0, 4.0});
 *
 * The vector is populated from a comma-separated list. If the key is
 * missing or parsing fails, the provided default vector is used.
 *
 * ----------------------------------------------------------------------
 * Fixed-size array access
 * ----------------------------------------------------------------------
 *
 * Fixed-size arrays can be retrieved using either std::unique_ptr<T[]>
 * or legacy raw pointers.
 *
 *     static const double default_ids[] = {1.0, 2.0, 4.0};
 *
 *     double* arr = nullptr;
 *     cfg.getTo(arr, 3, "arr", default_ids);
 *
 *     // Use arr[0..2]
 *     // ...
 *
 *     delete[] arr;  // caller owns the memory
 *
 * The array size is validated against the expected size. If a size
 * mismatch occurs, the fallback array is used.
 *
 * ----------------------------------------------------------------------
 * Explicit failure policies and validation across input files
 * ----------------------------------------------------------------------
 *
 * getToIfRequired() reads valid values in every mode. Its final policy
 * argument is an integer, not a module-enable flag:
 *
 * - 0: Report an error. Throw immediately without a collector; otherwise
 *      append the error and assign the fallback so validation can continue.
 * - 1: Warn and assign the fallback (the policy used by getTo()).
 * - 2: Assign the fallback silently.
 *
 *     ParameterErrors errors;
 *     ConfigParser global("global.in", &errors);
 *     ConfigParser material("material.in", &errors);
 *
 *     int nx = 0;
 *     double mobility = 0.0;
 *     bool verbose = false;
 *     global.getToIfRequired(nx, "nx", 0, 0);
 *     material.getToIfRequired(mobility, "mobility", 1.0, 1);
 *     global.getToIfRequired(verbose, "verbose", false, 2);
 *     global.check(nx > 0, "nx", "must be positive");
 *
 *     std::vector<double> spacing;
 *     global.getToIfRequired(spacing, "spacing",
 *                            std::vector<double>{1.0, 1.0, 1.0}, 0, 3);
 *
 *     // Validate text choices explicitly; key lookup stays case-sensitive.
 *     std::string mode;
 *     global.getTo(mode, "mode", std::string("auto"));
 *     mode = ConfigParser::lower(mode);
 *     if (mode != "auto" && mode != "manual") {
 *         global.error("mode", "expected auto or manual");
 *     }
 *     if (global.contains("legacy_mode")) {
 *         global.error("legacy_mode", "this option is no longer supported");
 *     }
 *
 *     errors.throw_if_any(); // Call before using the collected configuration.
 *
 * The collector must outlive every parser that uses it. It keeps messages
 * until destruction; throw_if_any() does not clear them. Application checks
 * may add further messages after a failed read has assigned its fallback.
 * File-open failures are printed immediately by the constructor; they are
 * not added to the collector. Required reads from that empty parser still
 * report missing keys through the selected failure policy.
 *
 * ----------------------------------------------------------------------
 * Enum values and derived fixed-size vectors
 * ----------------------------------------------------------------------
 *
 *     enum class Boundary : int { Free = 0, Periodic = 1 };
 *     Boundary boundary = Boundary::Free;
 *     cfg.getTo(boundary, "boundary", Boundary::Free);
 *     cfg.check(boundary == Boundary::Free || boundary == Boundary::Periodic,
 *               "boundary", "expected 0 or 1");
 *
 *     std::vector<double> coefficients;
 *     cfg.getOrDerived(coefficients, "coefficients",
 *                      std::vector<double>{1.0, 1.0, 1.0}, 3,
 *                      "isotropic coefficients");
 *
 * Enums are parsed through their underlying integer type; allowed enum
 * states remain the application's responsibility. Fixed-size vector
 * fallbacks are resized: excess values are truncated, missing ones are
 * value-initialized. A present but invalid derived value warns and falls
 * back; a missing value logs a derivation only when a reason is supplied.
 */

/**
 * @brief Type trait to detect if a type is an instantiation of std::vector.
 *
 * Standard std::is_same_v check fails when T is a primitive type (like long)
 * because accessing T::value_type becomes a syntax error. This trait provides
 * a safe way to check for vector types during compile-time.
 */
template <typename T>
struct is_vector : std::false_type {};
template <typename U, typename Alloc>
struct is_vector<std::vector<U, Alloc>> : std::true_type {};

/**
 * @brief Helper constant that strips const/volatile qualifiers and references
 * before performing the is_vector check.
 *
 * This ensures that types like 'const std::vector<int>&' are correctly
 * identified as vectors.
 */
template <typename T>
inline constexpr bool is_vector_v = is_vector<std::remove_cv_t<std::remove_reference_t<T>>>::value;

/**
 * @brief Collects parameter errors from one or more input files.
 * @details Stores messages in insertion order, without deduplication or
 * application-specific validation. Call throw_if_any() after all reads and
 * checks, before using values that may have fallen back after an error.
 */
class ParameterErrors {
    std::vector<std::string> error_messages;
  public:
    /**
     * @brief Appends one diagnostic without throwing a validation exception.
     * @param message Complete diagnostic text, normally supplied by ConfigParser.
     */
    void add(const std::string& message) { error_messages.push_back(message); }
    /**
     * @brief Throws a combined diagnostic if any errors have been collected.
     * @throws std::runtime_error Summary containing the count and all messages.
     * @note Returns normally when empty; stored messages are never cleared here.
     */
    void throw_if_any() const {
        if (error_messages.empty()) return;
        std::string summary = "Parameter errors (" + std::to_string(error_messages.size()) + "):\n";
        for (const auto& message : error_messages) summary += " - " + message + "\n";
        throw std::runtime_error(summary);
    }
};

/**
 * @brief Reads case-sensitive key/value parameters with explicit fallback policies.
 * @details Supports comments, ignored section headings, typed assignment, and
 * optional shared error collection. Physical validity is checked by callers.
 */
class ConfigParser {
  private:
    std::map<std::string, std::string> data;
    std::string filename_;
    ParameterErrors* errors_ = nullptr; // Non-owning; collector must outlive this parser.

    /**
     * @brief Converts various types to a string representation.
     * @param val Value to convert.
     * @return String representation of the value.
     */
    template <typename T>
    std::string toString(const T& val) const {
        std::string res = "";
        if constexpr (std::is_same_v<T, bool>) {
            res = val ? "true" : "false";
        } else if constexpr (std::is_enum_v<T>) {
            res = toString(static_cast<std::underlying_type_t<T>>(val));
        } else {
            std::ostringstream oss;
            oss << val;
            res = oss.str();
        }
        return res;
    }
    template <typename T>
    std::string toString(const std::vector<T>& val) const {
        std::string res = "[";
        for (size_t i = 0; i < val.size(); ++i) {
            res += toString(val[i]);
            if (i + 1 < val.size()) res += ", ";
        }
        res += "]";
        return res;
    }
    /**
     * @brief Trims leading and trailing whitespace from a string.
     * @param s The input string.
     * @return The trimmed string.
     */
    static std::string trim(const std::string& s) {
        size_t start = s.find_first_not_of(" \t\r\n");
        if (start == std::string::npos) return ""; // The string contains only whitespace

        size_t end = s.find_last_not_of(" \t\r\n");
        return s.substr(start, end - start + 1);
    }

    /**
     * @brief Strips single-line comments starting with '//' or '#'.
     * @param line Raw input line from file.
     * @return Line content before the comment marker.
     */
    static std::string removeComment(const std::string& line) {
        size_t pos1 = line.find("//");
        size_t pos2 = line.find("#");

        size_t pos = std::string::npos;

        // Determine which comment marker appears first
        if (pos1 != std::string::npos && pos2 != std::string::npos)
            pos = std::min(pos1, pos2);
        else if (pos1 != std::string::npos)
            pos = pos1;
        else
            pos = pos2;

        // If no comment marker is found, return the original line
        return (pos == std::string::npos) ? line : line.substr(0, pos);
    }

    /**
     * @brief Parses a string representation of an array into individual elements.
     * * This function removes enclosing brackets '[]', splits the content by commas,
     * and further tokenizes each part by whitespace. Leading and trailing
     * whitespace from each resulting token is removed.
     * * @param s The input string formatted as "[item1, item2 ...]".
     * @return A vector of strings containing the processed elements.
     */
    static std::vector<std::string> splitArray(const std::string& s) {
        std::string str = s;

        // Remove leading '[' and trailing ']'
        if (!str.empty() && str.front() == '[') str.erase(str.begin());
        if (!str.empty() && str.back() == ']') str.pop_back();

        std::vector<std::string> result;
        std::string token;
        std::stringstream ss(str);

        // Split by comma delimiter
        while (std::getline(ss, token, ',')) {
            // Further tokenize by whitespace to handle multi-item segments
            std::stringstream ss2(token);
            std::string sub;
            while (ss2 >> sub) {
                result.push_back(trim(sub));
            }
        }

        return result;
    }

    /**
     * @brief Logs a standardized warning message to stderr.
     */
    void warn(const std::string& type, const std::string& key, const std::string& msg) const {
        std::cerr << "[Config][" << type << "] " << key << ": " << msg << std::endl;
    }

    /**
     * @brief Attempts to parse a string into a value of type T.
     *
     * This function converts a raw string into the requested type T using
     * type-specific parsing rules. It does not throw exceptions; instead,
     * it returns a boolean indicating whether parsing succeeded.
     *
     * Supported behaviors:
     *
     * - bool:
     *   Accepts case-insensitive keywords such as:
     *   "true"/"false", "1"/"0", "yes"/"no", "on"/"off".
     *
     * - std::string:
     *   Returned as-is without modification.
     *
     * - char:
     *   Requires exactly one character.
     *
     * - Enum types:
     *   Parsed as the underlying integer type, then cast to T. Whether the
     *   result names an allowed enumerator must be checked by the caller.
     *
     * - Integral types:
     *   Parsed via a floating-point intermediate to support scientific notation
     *   (e.g., "1e3"). The value must:
     *     - Be finite (not NaN or infinity)
     *     - Represent an exact integer (no fractional part)
     *     - Fall within the target type's range
     *     - Be non-negative for unsigned types
     *
     * - Floating-point and other stream-extractable types:
     *   Parsed using std::stringstream with full-consumption validation
     *   (no trailing non-whitespace characters allowed).
     *
     * @tparam T The target type to parse into.
     * @param raw The input string to parse.
     * @param out Output parameter that receives the parsed value on success.
     * @return true if parsing succeeds and @p out is assigned; false otherwise.
     *
     * @note This function does not perform logging or fallback handling.
     *       Callers are expected to handle failures appropriately.
     *
     * @note Several branches return early on success or invalid input; the
     *       remaining paths return the local result flag at the end.
     */
    template <typename T>
    bool tryParse(const std::string& raw, T& out) const {
        bool res = false;
        // Boolean parsing (accepts multiple textual representations)
        if constexpr (std::is_same_v<T, bool>) {
            const std::string v = lower(raw);

            if (v == "true" || v == "1" || v == "yes" || v == "on") {
                out = true;
                return true;
            }
            if (v == "false" || v == "0" || v == "no" || v == "off") {
                out = false;
                return true;
            }
            res = false;
        }

        // String passthrough
        else if constexpr (std::is_same_v<T, std::string>) {
            out = raw;
            res = true;
        }

        // Char parsing (single character)
        else if constexpr (std::is_same_v<T, char>) {
            // To be more cautious, you can strengthen the restrictions on input content
            // if (raw.size() != 1) return false;
            if (raw.size() != 1) return false;
            out = raw[0];
            res = true;
        }

        // Enum representation is generic; the application validates allowed states.
        else if constexpr (std::is_enum_v<T>) {
            std::underlying_type_t<T> value{};
            res = tryParse(raw, value);
            if (res) out = static_cast<T>(value);
        }

        // Integral parsing with strict validation and range checking
        else if constexpr (std::is_integral_v<T>) {
            std::stringstream ss(raw);
            double temp;

            // 1. Attempt parsing as double to support scientific notation
            if (!(ss >> temp)) return false;

            // 2. Ensure no trailing junk characters
            char c;
            if (ss >> c) return false;

            // 3. Finite check
            if (!std::isfinite(temp)) return false;

            // 4. Integer equivalence
            double rounded = std::round(temp);
            if (std::fabs(temp - rounded) > 1e-12) return false;

            // 5. Unsigned check
            if constexpr (std::is_unsigned_v<T>) {
                if (rounded < 0.0) return false;
            }

            // 6. Range check
            if (rounded < static_cast<double>(std::numeric_limits<T>::lowest()) || rounded > static_cast<double>(std::numeric_limits<T>::max())) {
                return false;
            }

            out = static_cast<T>(rounded);
            res = true;
        }

        // Floating-point and other stream-extractable types
        else {
            std::stringstream ss(raw);
            ss >> out;
            res = !(ss.fail() || !(ss >> std::ws).eof());
        }
        return res;
    }

    /**
     * @brief Retrieves a value cast to type T.
     * @tparam T The desired return type (int, float, string, etc.).
     * @param key The configuration key.
     * @param defaultVal Fallback value if key is missing or parsing fails.
     * @param failure_mode 0 reports via error(); 1 warns; 2 falls back silently.
     *        Public policy-based overloads validate this argument before calling.
     * @return Parsed value, or defaultVal when failure handling returns normally.
     * @throws std::runtime_error For mode 0 failures without an error collector.
     */
    template <typename T>
    T get(const std::string& key, T defaultVal = T{}, int failure_mode = 1) const {
        // Look up the key in the internal map
        auto it = data.find(key);
        if (it == data.end()) {
            if (failure_mode == 0) error(key, "missing required parameter");
            if (failure_mode == 1) warn("Missing", key, "using default " + toString(defaultVal));
            return defaultVal;
        }

        const std::string& raw = it->second;
        T value{};
        // String type specialization: return as-is
        if constexpr (std::is_same_v<T, std::string>) {
            return raw;
        }

        // Vector or array type
        else if constexpr (is_vector_v<T>) {
            using Elem = typename T::value_type;

            T result{}; // vector<T>
            auto tokens = splitArray(raw);

            result.reserve(tokens.size());

            for (const auto& tok : tokens) {
                Elem value{};
                if (!tryParse<Elem>(tok, value)) {
                    if (failure_mode == 0) error(key, "invalid array element");
                    if (failure_mode == 1) warn("TypeError", key, "invalid array element '" + tok + "', using default");
                    return defaultVal;
                }
                result.push_back(value);
            }

            return result;
        }

        else {

            if (!tryParse<T>(raw, value)) {
                if (failure_mode == 0) error(key, "invalid value");
                if (failure_mode == 1) warn("ParseError", key, "invalid integer '" + raw + "', using default " + toString(defaultVal));
                return defaultVal;
            }
        }
        return value;
    }

  public:
    /**
     * @brief Constructs the parser and loads configuration from a file.
     * @param filename Path to the configuration file, also used in diagnostics.
     * @param errors Optional non-owning collector for error() and check() failures.
     *        It must outlive this parser; nullptr enables immediate exceptions.
     * @note Failure to open the file prints to stderr and leaves the parser empty;
     *       it neither throws a validation exception nor records a collector error.
     * @note Keys remain case-sensitive. Sections are ignored, duplicate keys use
     *       the last value, and a first-line UTF-8 BOM is removed.
     */
    explicit ConfigParser(const std::string& filename, ParameterErrors* errors = nullptr) : filename_(filename), errors_(errors) {
        std::ifstream file(filename);
        if (!file.is_open()) {
            std::cerr << "Failed to open config file: " << filename << std::endl;
            return;
        }

        std::string line;
        bool first_line = true;
        while (std::getline(file, line)) {
            if (first_line && line.compare(0, 3, "\xEF\xBB\xBF") == 0) line.erase(0, 3);
            first_line = false;
            // Remove comments first
            line = removeComment(line);

            // Remove leading and trailing whitespace
            line = trim(line);

            // Skip empty lines
            if (line.empty() || line.front() == ';') continue;
            if (line.front() == '[' && line.back() == ']') {
                continue;
            }

            // Find key-value separator
            size_t eq = line.find('=');
            if (eq == std::string::npos) {
                continue;
            }

            // Extract key and value
            std::string key = trim(line.substr(0, eq));
            std::string val = trim(line.substr(eq + 1));

            // Store only valid keys
            if (!key.empty()) data[key] = val;
        }
    }

    /**
     * @brief Checks whether an exact, case-sensitive key exists.
     * @param key Key to look up; no trimming or normalization is performed.
     * @return true for a stored key, even if its value is empty or invalid.
     */
    bool contains(const std::string& key) const {
        return data.find(key) != data.end();
    }

    /**
     * @brief Reports a parameter error with filename, key, and raw-value context.
     * @param key Associated key; missing keys use a default/derived/missing marker.
     * @param reason Caller-supplied explanation of the failure.
     * @throws std::runtime_error Immediately when no collector is attached.
     * @note With a collector, appends the message and returns without throwing
     *       a validation exception. No value is changed by this method.
     */
    void error(const std::string& key, const std::string& reason) const {
        const auto it = data.find(key);
        const std::string message = filename_ + ": " + key + " = " + (it == data.end() ? "<default/derived or missing>" : it->second) + ": " + reason;
        if (errors_) errors_->add(message);
        else throw std::runtime_error(message);
    }
    /**
     * @brief Reports a caller-defined validation failure when valid is false.
     * @param valid Result of an application-specific validity check.
     * @param key Key to associate with the diagnostic.
     * @param reason Explanation passed to error() on failure.
     * @throws std::runtime_error On failure when no collector is attached.
     * @note Does nothing when valid is true; otherwise uses error()'s policy.
     */
    void check(bool valid, const std::string& key, const std::string& reason) const {
        if (!valid) error(key, reason);
    }

    /**
     * @brief Returns a lowercased copy using std::tolower in the current C locale.
     * @param value Text to normalize, typically a boolean or named option.
     * @return Lowercased text; whitespace is preserved.
     * @note Does not normalize stored keys or alter ordinary string retrieval.
     */
    static std::string lower(std::string value) {
        std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return value;
    }

    /**
     * @brief Assigns a configuration value to a reference.
     * @see get()
     * @tparam T The desired return type (int, float, string, etc.).
     * @param out Destination assigned the parsed value or fallback.
     * @param key The configuration key.
     * @param defaultVal Fallback converted to T when missing or invalid.
     * @note Missing or invalid values warn and fall back, even with a collector.
     */
    template <typename T, typename U>
    void getTo(T& out, const std::string& key, U defaultVal) const {
        out = get<T>(key, static_cast<T>(defaultVal));
    }
    /**
     * @brief Reads a vector with an exact size, warning and falling back on failure.
     * @tparam T Destination vector type.
     * @tparam U Fallback type convertible to T.
     * @param out Destination vector.
     * @param key Case-sensitive configuration key.
     * @param defaultVal Fallback resized to fixed_size before use.
     * @param fixed_size Required element count; resizing truncates or value-initializes.
     */
    template <typename T, typename U, std::enable_if_t<is_vector_v<T>, int> = 0>
    void getTo(T& out, const std::string& key, U defaultVal, std::size_t fixed_size) const {
        T fallback = static_cast<T>(defaultVal);
        fallback.resize(fixed_size);

        T parsed = get<T>(key, fallback);
        if (parsed.size() != fixed_size) {
            warn("SizeError", key,
                "mismatch. Expected " + std::to_string(fixed_size) + ", got " + std::to_string(parsed.size()) + "; using default " + toString(fallback));
            out = fallback;
            return;
        }
        out = std::move(parsed);
    }
    /**
     * @brief Reads a value with T{} as the fallback.
     * @tparam T Destination value type.
     * @param out Destination assigned the parsed value or T{}.
     * @param key Case-sensitive configuration key.
     * @note Missing or invalid values emit a warning.
     */
    template <typename T>
    void getTo(T& out, const std::string& key) const {
        out = get<T>(key);
    }

    /**
     * @brief Fetches a configuration array and assigns it to a unique_ptr.
     * This overload validates the array size against expected_size. If a size mismatch
     * occurs, it falls back to the provided defaultVal.
     * @tparam T The element type of the array.
     * @param out Reference to the unique_ptr to be populated.
     * @param expected_size The required number of elements.
     * @param key The configuration key.
     * @param defaultVal (optional) Pointer to a fallback array. Must contain at least expected_size elements.
     */
    template <typename T>
    void getTo(std::unique_ptr<T[]>& out, std::size_t expected_size, const std::string& key, const T* defaultVal = nullptr) const {
        // 1. Attempt to fetch configuration data into a temporary vector
        std::vector<T> tmp;
        getTo(tmp, key);

        // 2. Validate size; if correct, move data to the output array
        if (tmp.size() == expected_size) {
            out = std::make_unique<T[]>(expected_size);
            for (std::size_t i = 0; i < expected_size; ++i) {
                out[i] = std::move(tmp[i]);
            }
            return;
        }

        // 3. Error case: Key exists but has wrong number of elements
        // Only warn if tmp is NOT empty (meaning data was found but size is wrong)
        if (!tmp.empty()) {
            warn("SizeError", key, " mismatch. Expected " + std::to_string(expected_size) + ", got " + std::to_string(tmp.size()));
        }

        // 4. Fallback logic: initialize output array and populate with defaults or zeros
        out = std::make_unique<T[]>(expected_size);
        if (defaultVal) {
            // Precondition: defaultVal must have at least expected_size elements
            for (std::size_t i = 0; i < expected_size; ++i) {
                out[i] = defaultVal[i];
            }
            return;
        }

        // 5. Ultimate fallback: zero-initialization if no defaultVal is provided
        warn("DefaultError", key, " Default value is null; performing zero-initialization");
        for (std::size_t i = 0; i < expected_size; ++i) {
            out[i] = T{};
        }
    }

    /**
     * @brief Fetches a configuration array and assigns it to a legacy raw pointer.
     * This overload is provided for compatibility with legacy code using C-style
     * arrays. Internally, it reuses the unique_ptr-based implementation for parsing,
     * validation, and fallback handling.
     *
     * @tparam T Element type.
     * @param out Raw pointer to receive the allocated array. Must be nullptr or
     *        previously allocated with new[]; will be released via delete[].
     * @param expected_size Required number of elements.
     * @param key Configuration key.
     * @param defaultVal Optional fallback array; must contain at least expected_size
     *        elements if provided.
     *
     * @note Ownership is transferred to the caller, who must call delete[].
     */
    template <typename T>
    void getTo(T*& out, std::size_t expected_size, const std::string& key, const T* defaultVal = nullptr) const {
        std::unique_ptr<T[]> tmp;
        getTo(tmp, expected_size, key, defaultVal);
        delete[] out;
        out = tmp.release();
    }

    /**
     * @brief Retrieves a value or computes it from a fallback if missing.
     * If the configuration key exists, the value is retrieved from the config.
     * Otherwise, the provided fallback value is used and the derivation is logged.
     * @tparam T Copyable value type supported by getTo(), including vectors.
     * @param out Reference to store the result.
     * @param key The configuration key.
     * @param fallbackValue Value to use if key is not found.
     * @param reason Description for why the fallback/derivation is used.
     *
     * @note A present but invalid value warns and uses fallbackValue.
     *       This overload does not enforce vector length; use the fixed-size
     *       overload for that. Owning pointers require caller-side derivation.
     */
    template <typename T>
    void getOrDerived(T& out, const std::string& key, const T& fallbackValue, const std::string& reason = "") const {
        if (contains(key)) {
            getTo(out, key, fallbackValue);
        } else {
            out = fallbackValue;
            if (!reason.empty()) warn("Derived", key, reason + " -> " + toString(out));
        }
    }

    /**
     * @brief Reads an exact-size vector or assigns a resized derived fallback.
     * @tparam T Destination vector type.
     * @param out Destination vector.
     * @param key Case-sensitive configuration key.
     * @param fallbackValue Fallback truncated or value-initialized to fixed_size.
     * @param fixed_size Required element count.
     * @param reason Optional derivation message, emitted only for a missing key.
     * @note Present invalid values or wrong lengths warn and use the fallback.
     */
    template <typename T, std::enable_if_t<is_vector_v<T>, int> = 0>
    void getOrDerived(T& out, const std::string& key, const T& fallbackValue, std::size_t fixed_size, const std::string& reason = "") const {
        if (contains(key)) {
            getTo(out, key, fallbackValue, fixed_size);
        } else {
            out = fallbackValue;
            out.resize(fixed_size);
            if (!reason.empty()) warn("Derived", key, reason + " -> " + toString(out));
        }
    }

    /**
     * @brief Reads a value with an explicit missing/invalid-value policy.
     * @tparam T Destination value type.
     * @tparam U Fallback type convertible to T.
     * @param out Destination assigned the parsed value or fallback.
     * @param key Case-sensitive configuration key.
     * @param defaultVal Fallback converted to T.
     * @param failure_mode 0: report an error; 1: warn and fall back;
     *        2: silently fall back. Valid values are read in every mode.
     * @throws std::invalid_argument If failure_mode is outside [0, 2].
     * @throws std::runtime_error For mode 0 failure without a collector.
     * @note With a collector, mode 0 records the error and assigns the fallback;
     *       call ParameterErrors::throw_if_any() before using the configuration.
     *       This argument is not a module-enable switch.
     */
    template <typename T, typename U>
    void getToIfRequired(T& out, const std::string& key, U defaultVal, int failure_mode) const {
        if (failure_mode < 0 || failure_mode > 2) throw std::invalid_argument("Parameter failure mode must be 0, 1, or 2");
        out = get<T>(key, static_cast<T>(defaultVal), failure_mode);
    }
    /**
     * @brief Reads an exact-size vector using an explicit failure policy.
     * @tparam T Destination vector type.
     * @tparam U Fallback type convertible to T.
     * @param out Destination vector.
     * @param key Case-sensitive configuration key.
     * @param defaultVal Fallback resized to fixed_size before reading.
     * @param failure_mode 0 reports through error(); 1 warns; 2 falls back silently.
     * @param fixed_size Required element count, also enforced for valid parsed lists.
     * @throws std::invalid_argument If failure_mode is outside [0, 2].
     * @throws std::runtime_error For mode 0 failure without a collector.
     * @note Missing keys, invalid elements, and wrong lengths use the same policy.
     *       With a collector, mode 0 records the failure and assigns the fallback.
     */
    template <typename T, typename U, std::enable_if_t<is_vector_v<T>, int> = 0>
    void getToIfRequired(T& out, const std::string& key, U defaultVal, int failure_mode, std::size_t fixed_size) const {
        if (failure_mode < 0 || failure_mode > 2) throw std::invalid_argument("Parameter failure mode must be 0, 1, or 2");
        T fallback = static_cast<T>(defaultVal);
        fallback.resize(fixed_size);
        T parsed = get<T>(key, fallback, failure_mode);
        if (parsed.size() != fixed_size) {
            if (failure_mode == 0) error(key, "invalid array length");
            if (failure_mode == 1) warn("SizeError", key, "array length mismatch; using default " + toString(fallback));
            out = std::move(fallback);
        } else {
            out = std::move(parsed);
        }
    }
};
