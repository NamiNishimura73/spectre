// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/CoordinateMaps/CoonsPatch.hpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/CoordinateMaps/Wedge.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/Domain/CoordinateMaps/TestMapHelpers.hpp"
#include "Utilities/Serialization/Serialize.hpp"

namespace domain {
namespace {
using CoonsPatch = CoordinateMaps::CoonsPatch;
using Edge = CoordinateMaps::CoonsPatch::Edge;

// Four straight edges: the Coons patch is the bilinear map onto the
// quadrilateral (here an axis-aligned rectangle, i.e. an affine map)
void test_rectangle() {
  INFO("Rectangle");
  const double x0 = -1.5;
  const double x1 = 2.5;
  const double y0 = 0.5;
  const double y1 = 3.0;
  const CoonsPatch map{Edge::segment({{x0, y0}}, {{x1, y0}}),
                       Edge::segment({{x0, y1}}, {{x1, y1}}),
                       Edge::segment({{x0, y0}}, {{x0, y1}}),
                       Edge::segment({{x1, y0}}, {{x1, y1}})};
  for (const double xi : {-1.0, -0.3, 0.0, 0.7, 1.0}) {
    for (const double eta : {-1.0, -0.6, 0.0, 0.2, 1.0}) {
      CAPTURE(xi);
      CAPTURE(eta);
      const std::array<double, 2> expected{
          {x0 + 0.5 * (xi + 1.0) * (x1 - x0),
           y0 + 0.5 * (eta + 1.0) * (y1 - y0)}};
      CHECK_ITERABLE_APPROX(map(std::array{xi, eta}), expected);
    }
  }
  const auto jac = map.jacobian(std::array{0.1, -0.4});
  CHECK(get<0, 0>(jac) == approx(0.5 * (x1 - x0)));
  CHECK(get<1, 1>(jac) == approx(0.5 * (y1 - y0)));
  CHECK(get<0, 1>(jac) == approx(0.0));
  CHECK(get<1, 0>(jac) == approx(0.0));
  test_suite_for_map_on_unit_cube(map);
}

// A general (non-rectangular) quadrilateral with straight edges
void test_quadrilateral() {
  INFO("Quadrilateral");
  const std::array<double, 2> p00{{0.0, 0.0}};
  const std::array<double, 2> p10{{2.0, 0.3}};
  const std::array<double, 2> p01{{-0.4, 1.5}};
  const std::array<double, 2> p11{{1.7, 2.2}};
  const CoonsPatch map{Edge::segment(p00, p10), Edge::segment(p01, p11),
                       Edge::segment(p00, p01), Edge::segment(p10, p11)};
  CHECK_ITERABLE_APPROX(map(std::array{-1.0, -1.0}), p00);
  CHECK_ITERABLE_APPROX(map(std::array{1.0, -1.0}), p10);
  CHECK_ITERABLE_APPROX(map(std::array{-1.0, 1.0}), p01);
  CHECK_ITERABLE_APPROX(map(std::array{1.0, 1.0}), p11);
  test_suite_for_map_on_unit_cube(map);
}

// The projected arc reproduces the outer face of a non-equiangular Wedge<2>
// with outer sphericity 1, for full and half wedges.
void test_projected_arc_matches_wedge() {
  INFO("Projected arc matches Wedge<2> outer face");
  const double radius_inner = 0.8;
  const double radius_outer = 3.0;
  using Wedge2D = CoordinateMaps::Wedge<2>;
  const auto aligned = OrientationMap<2>::create_aligned();
  // In 2D the Wedge's radial logical coordinate is index 0 and the angular one
  // is index 1. The aligned wedge points along +x.
  const Wedge2D full_wedge{radius_inner,
                           radius_outer,
                           1.0,
                           1.0,
                           aligned,
                           false,
                           Wedge2D::WedgeHalves::Both,
                           CoordinateMaps::Distribution::Linear};
  const Wedge2D upper_wedge{radius_inner,
                            radius_outer,
                            1.0,
                            1.0,
                            aligned,
                            false,
                            Wedge2D::WedgeHalves::UpperOnly,
                            CoordinateMaps::Distribution::Linear};
  const auto full_arc = Edge::projected_arc({{0.0, 0.0}}, radius_outer,
                                            {{1.0, -1.0}}, {{1.0, 1.0}});
  const auto upper_arc = Edge::projected_arc({{0.0, 0.0}}, radius_outer,
                                             {{1.0, 0.0}}, {{1.0, 1.0}});
  for (const double eta : {-1.0, -0.75, -0.2, 0.0, 0.4, 0.9, 1.0}) {
    CAPTURE(eta);
    const double s = 0.5 * (eta + 1.0);
    CHECK_ITERABLE_APPROX(full_arc(s), full_wedge(std::array{1.0, eta}));
    CHECK_ITERABLE_APPROX(upper_arc(s), upper_wedge(std::array{1.0, eta}));
  }
  // Scale of the segment endpoints does not matter, and a shifted center
  // shifts the arc
  const auto scaled_arc = Edge::projected_arc({{1.0, 2.0}}, radius_outer,
                                              {{5.0, 0.0}}, {{5.0, 5.0}});
  for (const double s : {0.0, 0.3, 1.0}) {
    const auto expected = upper_arc(s);
    CHECK_ITERABLE_APPROX(scaled_arc(s),
                          (std::array{expected[0] + 1.0, expected[1] + 2.0}));
  }
}

// The circular arc is linear in the angle
void test_circular_arc() {
  INFO("Circular arc");
  const auto arc = Edge::circular_arc({{1.0, 2.0}}, 3.0, 0.25 * M_PI, M_PI);
  for (const double s : {0.0, 0.2, 0.5, 1.0}) {
    const double phi = 0.25 * M_PI + s * 0.75 * M_PI;
    CHECK_ITERABLE_APPROX(arc(s), (std::array{1.0 + 3.0 * cos(phi),
                                              2.0 + 3.0 * sin(phi)}));
  }
}

// The cosine arc is linear in cos(phi) and lies on the same circle
void test_cosine_arc() {
  INFO("Cosine arc");
  const auto arc = Edge::cosine_arc({{1.0, 2.0}}, 3.0, 0.25 * M_PI, 0.75 * M_PI);
  const double c0 = cos(0.25 * M_PI);
  const double c1 = cos(0.75 * M_PI);
  for (const double s : {0.0, 0.2, 0.5, 1.0}) {
    const double phi = acos(c0 + s * (c1 - c0));
    CHECK_ITERABLE_APPROX(arc(s), (std::array{1.0 + 3.0 * cos(phi),
                                              2.0 + 3.0 * sin(phi)}));
  }
  // Same end points as the circular arc
  const auto circular =
      Edge::circular_arc({{1.0, 2.0}}, 3.0, 0.25 * M_PI, 0.75 * M_PI);
  CHECK_ITERABLE_APPROX(arc(0.0), circular(0.0));
  CHECK_ITERABLE_APPROX(arc(1.0), circular(1.0));
}

// Edge derivatives against finite differences
void test_edge_derivatives() {
  INFO("Edge derivatives");
  const std::array<Edge, 5> edges{
      {Edge::segment({{0.1, -0.2}}, {{1.3, 0.7}}),
       Edge::projected_arc({{0.5, 0.0}}, 2.0, {{-1.0, 0.0}}, {{-1.0, 1.0}}),
       Edge::tanh_curve(-4.0, 0.0, 10.0, -0.6, 1.0),
       Edge::circular_arc({{0.3, -0.1}}, 1.5, 0.25 * M_PI, 0.75 * M_PI),
       Edge::cosine_arc({{0.3, -0.1}}, 1.5, 0.25 * M_PI, 0.75 * M_PI)}};
  const double h = 1.e-6;
  for (const auto& edge : edges) {
    for (const double s : {0.0, 0.1, 0.5, 0.93, 1.0}) {
      CAPTURE(s);
      const auto deriv = edge.deriv(s);
      const auto plus = edge(s + h);
      const auto minus = edge(s - h);
      Approx custom_approx = Approx::custom().epsilon(1.e-7).scale(1.0);
      CHECK(deriv[0] == custom_approx((plus[0] - minus[0]) / (2.0 * h)));
      CHECK(deriv[1] == custom_approx((plus[1] - minus[1]) / (2.0 * h)));
    }
    // DataVector and double agree
    const DataVector s{0.0, 0.25, 0.8};
    const auto points = edge(s);
    const auto derivs = edge.deriv(s);
    for (size_t i = 0; i < s.size(); ++i) {
      CHECK_ITERABLE_APPROX((std::array{points[0][i], points[1][i]}),
                            edge(s[i]));
      CHECK_ITERABLE_APPROX((std::array{derivs[0][i], derivs[1][i]}),
                            edge.deriv(s[i]));
    }
  }
  // The tanh curve starts at (x0, y0) with slope dx/dy = amplitude / scale
  const auto tanh_edge = Edge::tanh_curve(-4.0, 0.0, 10.0, -0.6, 1.5);
  CHECK_ITERABLE_APPROX(tanh_edge(0.0), (std::array{-4.0, 0.0}));
  const auto d0 = tanh_edge.deriv(0.0);
  CHECK(d0[0] / d0[1] == approx(-0.6 / 1.5));
}

// The left D1 column of the multi-domain layout (comoving coordinates): the
// bottom is the upper half of the -x non-equiangular wedge face (phi from pi
// to 3pi/4), the left edge is the tilted D3t | D1 face, the right edge is a
// vertical segment from the 3pi/4 arc point, and the top is the pole.
void test_d1_column() {
  INFO("D1 column");
  const double radius = 4.465;
  const double y_top = 10.0;
  const double tilt = -0.558;  // w / s_x
  const double tilt_scale = 1.0;  // z_c / s_y
  const double x45 = -radius / M_SQRT2;
  const double y45 = radius / M_SQRT2;
  const double x_top_left = -radius + tilt * std::tanh(y_top / tilt_scale);
  const CoonsPatch map{
      Edge::projected_arc({{0.0, 0.0}}, radius, {{-1.0, 0.0}}, {{-1.0, 1.0}}),
      Edge::segment({{x_top_left, y_top}}, {{x45, y_top}}),
      Edge::tanh_curve(-radius, 0.0, y_top, tilt, tilt_scale),
      Edge::segment({{x45, y45}}, {{x45, y_top}})};
  // Each logical face reproduces its edge exactly
  for (const double u : {-1.0, -0.5, 0.0, 0.3, 1.0}) {
    CAPTURE(u);
    const double s = 0.5 * (u + 1.0);
    CHECK_ITERABLE_APPROX(map(std::array{u, -1.0}), map.bottom()(s));
    CHECK_ITERABLE_APPROX(map(std::array{u, 1.0}), map.top()(s));
    CHECK_ITERABLE_APPROX(map(std::array{-1.0, u}), map.left()(s));
    CHECK_ITERABLE_APPROX(map(std::array{1.0, u}), map.right()(s));
  }
  // The Jacobian is non-singular everywhere, including the lower-left corner
  // where the arc and the tilted face meet at a finite angle
  for (const double xi : {-1.0, -0.9, 0.0, 1.0}) {
    for (const double eta : {-1.0, -0.9, 0.0, 1.0}) {
      const auto jac = map.jacobian(std::array{xi, eta});
      const double det =
          get<0, 0>(jac) * get<1, 1>(jac) - get<0, 1>(jac) * get<1, 0>(jac);
      CAPTURE(xi);
      CAPTURE(eta);
      CHECK(det > 0.0);
    }
  }
  test_suite_for_map_on_unit_cube(map);
}

void test_errors() {
  INFO("Errors");
  CHECK_THROWS_WITH(
      (CoonsPatch{Edge::segment({{0.0, 0.0}}, {{1.0, 0.0}}),
                  Edge::segment({{0.0, 1.0}}, {{1.0, 1.0}}),
                  Edge::segment({{0.0, 0.0}}, {{0.0, 1.0}}),
                  Edge::segment({{1.1, 0.0}}, {{1.0, 1.0}})}),
      Catch::Matchers::ContainsSubstring("do not meet at the lower-right"));
  CHECK_THROWS_WITH(
      Edge::projected_arc({{0.0, 0.0}}, 1.0, {{-1.0, 0.0}}, {{1.0, 0.0}}),
      Catch::Matchers::ContainsSubstring("must not pass through its center"));
  CHECK_THROWS_WITH(
      Edge::projected_arc({{0.0, 0.0}}, -1.0, {{-1.0, 0.0}}, {{-1.0, 1.0}}),
      Catch::Matchers::ContainsSubstring("must be positive"));
  CHECK_THROWS_WITH(Edge::tanh_curve(0.0, 0.0, 1.0, 1.0, 0.0),
                    Catch::Matchers::ContainsSubstring("must be positive"));
  CHECK_THROWS_WITH(Edge::circular_arc({{0.0, 0.0}}, 0.0, 0.0, 1.0),
                    Catch::Matchers::ContainsSubstring("must be positive"));
  CHECK_THROWS_WITH(Edge::circular_arc({{0.0, 0.0}}, 1.0, 1.0, 1.0),
                    Catch::Matchers::ContainsSubstring("phi1 != phi0"));
  CHECK_THROWS_WITH(Edge::cosine_arc({{0.0, 0.0}}, 1.0, 0.0, 1.0),
                    Catch::Matchers::ContainsSubstring("0 < phi0, phi1 < pi"));
  CHECK_THROWS_WITH(Edge::cosine_arc({{0.0, 0.0}}, 1.0, 1.0, M_PI),
                    Catch::Matchers::ContainsSubstring("0 < phi0, phi1 < pi"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Domain.CoordinateMaps.CoonsPatch", "[Domain][Unit]") {
  test_rectangle();
  test_quadrilateral();
  test_projected_arc_matches_wedge();
  test_circular_arc();
  test_cosine_arc();
  test_edge_derivatives();
  test_d1_column();
  test_errors();
}
}  // namespace domain
