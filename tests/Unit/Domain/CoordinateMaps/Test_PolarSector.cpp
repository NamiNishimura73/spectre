// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoonsPatch.hpp"
#include "Domain/CoordinateMaps/PolarSector.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/Domain/CoordinateMaps/TestMapHelpers.hpp"

namespace domain {
namespace {
using PolarSector = CoordinateMaps::PolarSector;

// An annular sector (inner radius > 0): the generic map test suite applies
void test_annular_sector() {
  INFO("Annular sector");
  const PolarSector map{0.5, 2.0, 0.25 * M_PI, 0.75 * M_PI, {{10.0, 0.0}},
                        {{0.9, 0.1}}};
  test_suite_for_map_on_unit_cube(map);
  // Corners
  CHECK_ITERABLE_APPROX(
      map(std::array{-1.0, -1.0}),
      (std::array{10.0 + 0.9 * 0.5 * cos(0.25 * M_PI),
                  0.1 * 0.5 * sin(0.25 * M_PI)}));
  CHECK_ITERABLE_APPROX(
      map(std::array{1.0, 1.0}),
      (std::array{10.0 + 0.9 * 2.0 * cos(0.75 * M_PI),
                  0.1 * 2.0 * sin(0.75 * M_PI)}));
}

// A sector reaching down to the center (inner radius 0)
void test_sector_to_center() {
  INFO("Sector down to the center");
  const double radius = 1.5;
  const std::array<double, 2> center{{10.0, 0.0}};
  const std::array<double, 2> scale{{0.8958, 0.1}};
  for (const auto& [phi0, phi1] :
       std::array<std::array<double, 2>, 3>{{{{0.0, 0.25 * M_PI}},
                                             {{0.25 * M_PI, 0.75 * M_PI}},
                                             {{0.75 * M_PI, M_PI}}}}) {
    CAPTURE(phi0);
    CAPTURE(phi1);
    const PolarSector map{0.0, radius, phi0, phi1, center, scale};
    // The whole lower xi face maps to the center
    for (const double eta : {-1.0, -0.3, 0.0, 0.8, 1.0}) {
      CHECK_ITERABLE_APPROX(map(std::array{-1.0, eta}), center);
    }
    // The center maps back to (-1, 0)
    const auto center_logical = map.inverse(center);
    REQUIRE(center_logical.has_value());
    CHECK_ITERABLE_APPROX(*center_logical, (std::array{-1.0, 0.0}));
    // Inverse at interior points
    for (const double xi : {-0.9, -0.2, 0.5, 1.0}) {
      for (const double eta : {-1.0, -0.4, 0.0, 0.7, 1.0}) {
        CAPTURE(xi);
        CAPTURE(eta);
        const auto x = map(std::array{xi, eta});
        const auto logical = map.inverse(x);
        REQUIRE(logical.has_value());
        CHECK_ITERABLE_APPROX(*logical, (std::array{xi, eta}));
        // Jacobian and inverse Jacobian are inverses, det > 0 off the center
        const auto jac = map.jacobian(std::array{xi, eta});
        const auto inv_jac = map.inv_jacobian(std::array{xi, eta});
        for (size_t i = 0; i < 2; ++i) {
          for (size_t j = 0; j < 2; ++j) {
            double sum = 0.0;
            for (size_t k = 0; k < 2; ++k) {
              sum += jac.get(i, k) * inv_jac.get(k, j);
            }
            CHECK(sum == approx(i == j ? 1.0 : 0.0));
          }
        }
        CHECK(get<0, 0>(jac) * get<1, 1>(jac) -
                  get<0, 1>(jac) * get<1, 0>(jac) >
              0.0);
      }
    }
    // On the collapsed face the xi row of the inverse Jacobian (the face
    // normal) equals its regular limit, and the undefined eta row is set to
    // zero (no division by zero, which SpECTRE traps)
    const double drho_dxi = 0.5 * radius;
    for (const double eta : {-0.7, 0.0, 0.5}) {
      const double phi = phi0 + 0.5 * (eta + 1.0) * (phi1 - phi0);
      const auto inv_jac = map.inv_jacobian(std::array{-1.0, eta});
      CHECK(get<0, 0>(inv_jac) == approx(cos(phi) / (scale[0] * drho_dxi)));
      CHECK(get<0, 1>(inv_jac) == approx(sin(phi) / (scale[1] * drho_dxi)));
      CHECK(get<1, 0>(inv_jac) == 0.0);
      CHECK(get<1, 1>(inv_jac) == 0.0);
    }
    // DataVector and double agree
    // (includes a point on the collapsed face for the rho = 0 guard)
    const DataVector xi{-0.9, 0.0, 0.6, -1.0};
    const DataVector eta{0.3, -0.5, 1.0, 0.2};
    const auto x_dv = map(std::array{xi, eta});
    const auto jac_dv = map.jacobian(std::array{xi, eta});
    const auto inv_jac_dv = map.inv_jacobian(std::array{xi, eta});
    for (size_t p = 0; p < xi.size(); ++p) {
      const auto x = map(std::array{xi[p], eta[p]});
      CHECK(x_dv[0][p] == approx(x[0]));
      CHECK(x_dv[1][p] == approx(x[1]));
      const auto jac = map.jacobian(std::array{xi[p], eta[p]});
      const auto inv_jac = map.inv_jacobian(std::array{xi[p], eta[p]});
      for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
          CHECK(jac_dv.get(i, j)[p] == approx(jac.get(i, j)));
          CHECK(inv_jac_dv.get(i, j)[p] == approx(inv_jac.get(i, j)));
        }
      }
    }
    test_serialization(map);
    test_copy_semantics(map);
  }
  // Points on the negative x axis with y = -0 belong to the sector ending at
  // pi, not to an angle of -pi
  const PolarSector left{0.0, radius, 0.75 * M_PI, M_PI, center, scale};
  const auto logical = left.inverse({{center[0] - 0.5 * scale[0], -0.0}});
  REQUIRE(logical.has_value());
  CHECK((*logical)[1] == approx(1.0));
}

// The outer face of a PolarSector matches a CoonsPatch circular arc edge
// (in comoving coordinates)
void test_matches_circular_arc() {
  INFO("Outer face matches CoonsPatch::Edge::circular_arc");
  const PolarSector map{0.0, 1.5, 0.25 * M_PI, 0.75 * M_PI, {{0.0, 0.0}},
                        {{1.0, 1.0}}};
  const auto arc = CoordinateMaps::CoonsPatch::Edge::circular_arc(
      {{0.0, 0.0}}, 1.5, 0.25 * M_PI, 0.75 * M_PI);
  for (const double eta : {-1.0, -0.5, 0.0, 0.3, 1.0}) {
    CHECK_ITERABLE_APPROX(map(std::array{1.0, eta}), arc(0.5 * (eta + 1.0)));
  }
}

void test_errors() {
  INFO("Errors");
  CHECK_THROWS_WITH((PolarSector{-0.1, 1.0, 0.0, 1.0, {{0., 0.}}, {{1., 1.}}}),
                    Catch::Matchers::ContainsSubstring("non-negative"));
  CHECK_THROWS_WITH((PolarSector{1.0, 1.0, 0.0, 1.0, {{0., 0.}}, {{1., 1.}}}),
                    Catch::Matchers::ContainsSubstring("must be larger"));
  CHECK_THROWS_WITH((PolarSector{0.0, 1.0, 1.0, 1.0, {{0., 0.}}, {{1., 1.}}}),
                    Catch::Matchers::ContainsSubstring("phi0 < phi1"));
  CHECK_THROWS_WITH((PolarSector{0.0, 1.0, 0.0, 1.0, {{0., 0.}}, {{0., 1.}}}),
                    Catch::Matchers::ContainsSubstring("must be positive"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Domain.CoordinateMaps.PolarSector", "[Domain][Unit]") {
  test_annular_sector();
  test_sector_to_center();
  test_matches_circular_arc();
  test_errors();
}
}  // namespace domain
