// First-party bounded I/O only. Curve evaluation and JSON parsing are the
// unchanged pinned bbsolver author's ParseKeyBundleJson / EvalKeysAt APIs.
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "bbsolver/io/key_bundle_io.hpp"
#include "bbsolver/verify/verifier.hpp"

int main(int argc, char** argv) {
  try {
    if (argc != 6) throw std::runtime_error("keys.json times.f64 out.f64 N T required");
    const int n = std::stoi(argv[4]), t = std::stoi(argv[5]);
    if (n < 1 || n > 8 || t < 2 || t > 64) throw std::runtime_error("pilot shape limit");
    const std::uint16_t endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1 || sizeof(double) != 8)
      throw std::runtime_error("little-endian IEEE binary64 host required");
    std::ifstream keys_file(argv[1]);
    if (!keys_file) throw std::runtime_error("cannot open key bundle");
    const auto root = nlohmann::json::parse(keys_file);
    bbsolver::RequireKeyBundleJsonRoot(root);
    const auto bundle = bbsolver::ParseKeyBundleJson(root);
    if (bundle.property_results.size() != static_cast<std::size_t>(n))
      throw std::runtime_error("property count mismatch");
    std::vector<double> clock(t);
    std::ifstream times(argv[2], std::ios::binary);
    times.read(reinterpret_cast<char*>(clock.data()), t * sizeof(double));
    if (!times || times.peek() != std::char_traits<char>::eof())
      throw std::runtime_error("clock length mismatch");
    for (int j = 0; j < t; ++j)
      if (!std::isfinite(clock[j]) || (j && !(clock[j] > clock[j-1])))
        throw std::runtime_error("invalid clock");
    std::ofstream output(argv[3], std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("cannot create decoded file");
    for (const auto& property : bundle.property_results) {
      if (!property.converged || property.dimensions != 3 || property.keys.empty()
          || property.keys.size() > static_cast<std::size_t>(t))
        throw std::runtime_error("invalid property keys");
      double previous = -INFINITY;
      for (const auto& key : property.keys) {
        if (!std::isfinite(key.t_sec) || key.t_sec <= previous || key.v.size() != 3)
          throw std::runtime_error("invalid key identity");
        previous = key.t_sec;
        for (const double v : key.v)
          if (!std::isfinite(v)) throw std::runtime_error("nonfinite key");
      }
      for (const double time : clock) {
        const auto value = bbsolver::EvalKeysAt(property.keys, time);
        if (value.size() != 3) throw std::runtime_error("decoded dimension mismatch");
        for (const double v : value) {
          if (!std::isfinite(v)) throw std::runtime_error("nonfinite reconstruction");
          output.write(reinterpret_cast<const char*>(&v), sizeof(v));
        }
      }
    }
    if (!output) throw std::runtime_error("output write failed");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "bbsolver replay: " << error.what() << '\n';
    return 1;
  }
}
