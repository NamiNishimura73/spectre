// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Block.hpp"
#include "Domain/BlockLogicalCoordinates.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/Creators/HalfDiskPolar.hpp"
#include "Domain/Creators/RegisterDerivedWithCharm.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Framework/TestHelpers.hpp"
#include "Helpers/Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Helpers/Domain/DomainTestHelpers.hpp"

namespace domain {
namespace {
std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
create_boundary_condition() {
  return std::make_unique<
      TestHelpers::domain::BoundaryConditions::TestBoundaryCondition<2>>(
      Direction<2>::lower_xi(), 0);
}

// Parameters of the box_smallCore-like runs: r0 = 10, box column r in [6, 14]
constexpr double polar_radius = 1.5;
constexpr double box_half_length = 4.465;
constexpr double center = 10.;
constexpr std::array<double, 2> scale{{0.8958, 0.1}};

using AngularDistribution = CoordinateMaps::AngularDistribution;

creators::HalfDiskPolar make_creator(
    const bool with_boundary_conditions,
    const AngularDistribution middle = AngularDistribution::Linear) {
  return {polar_radius,
          box_half_length,
          center,
          scale,
          {{1.866025403784, 5.}},
          {{25., 50.}},
          1.,
          middle,
          std::unordered_map<std::string, std::array<size_t, 2>>{
              {"PolarLayer", {{2, 0}}},
              {"BoxLayer", {{1, 0}}},
              {"D1Box", {{1, 0}}},
              {"D3v", {{0, 0}}},
              {"D3t", {{0, 0}}},
              {"D0t", {{0, 0}}},
              {"D0u", {{0, 0}}}},
          std::array<size_t, 2>{{4, 4}},
          with_boundary_conditions ? create_boundary_condition() : nullptr,
          with_boundary_conditions ? create_boundary_condition() : nullptr};
}

void test_layout(const AngularDistribution middle) {
  INFO("Layout");
  CAPTURE(middle);
  const auto creator = make_creator(true, middle);
  const auto domain = creator.create_domain();
  const auto& blocks = domain.blocks();
  REQUIRE(blocks.size() == 15);
  const auto block_names = creator.block_names();
  for (size_t i = 0; i < blocks.size(); ++i) {
    CHECK(blocks[i].name() == block_names[i]);
  }
  CHECK(domain.block_groups() == creator.block_groups());
  CHECK(creator.block_groups().at("PolarLayer").size() == 3);
  CHECK(creator.block_groups().at("BoxLayer").size() == 3);

  // Expected number of neighbors per block (catches wrong corner numbering)
  const std::array<size_t, 15> expected_num_neighbors{
      {2, 3, 2,      // polar sectors: neighbors in eta + box layer
       3, 4, 3,      // box layer: polar + 1 or 2 box blocks + strip / D1Box
       3, 2, 2,      // D1Box (BoxUpperY, D3tUpper, D0tUpper); D3v
       3, 3, 3, 3,   // D3t, D0t
       2, 2}};       // D0u
  for (size_t i = 0; i < blocks.size(); ++i) {
    CAPTURE(blocks[i].name());
    CHECK(blocks[i].neighbors().size() == expected_num_neighbors[i]);
  }
  // The collapsed faces of the polar sectors are external, not neighbors
  for (size_t i = 0; i < 3; ++i) {
    CAPTURE(i);
    CHECK(blocks[i].external_boundaries().contains(Direction<2>::lower_xi()));
  }
  // Polar sector -> box layer across the R circle
  CHECK(blocks[0].neighbors().at(Direction<2>::upper_xi()).ids() ==
        std::unordered_set<size_t>{3});
  CHECK(blocks[1].neighbors().at(Direction<2>::upper_xi()).ids() ==
        std::unordered_set<size_t>{4});
  CHECK(blocks[2].neighbors().at(Direction<2>::upper_xi()).ids() ==
        std::unordered_set<size_t>{5});
  // Box layer -> outside the box (xi points outward, as in the polar layer)
  CHECK(blocks[3].neighbors().at(Direction<2>::upper_xi()).ids() ==
        std::unordered_set<size_t>{11});
  CHECK(blocks[4].neighbors().at(Direction<2>::upper_xi()).ids() ==
        std::unordered_set<size_t>{6});
  CHECK(blocks[5].neighbors().at(Direction<2>::upper_xi()).ids() ==
        std::unordered_set<size_t>{9});

  // Neighboring blocks agree on their shared faces
  test_physical_separation(blocks);
  test_initial_domain(domain, creator.initial_refinement_levels());

  // det J > 0 away from the collapsed faces (it vanishes there by design, so
  // the corner-based check of test_domain_creator does not apply)
  for (const auto& block : blocks) {
    CAPTURE(block.name());
    for (const double xi : {-0.9, 0.0, 1.0}) {
      for (const double eta : {-1.0, 0.0, 1.0}) {
        const tnsr::I<double, 2, Frame::BlockLogical> point{{{xi, eta}}};
        const auto jac = block.stationary_map().jacobian(point);
        CHECK(get<0, 0>(jac) * get<1, 1>(jac) -
                  get<0, 1>(jac) * get<1, 0>(jac) >
              0.0);
      }
    }
  }
  // The inverse Jacobian of the polar sectors is finite on the collapsed face
  // (xi row = face normal; the undefined eta row is set to zero)
  for (size_t i = 0; i < 3; ++i) {
    for (const double eta : {-0.6, 0.1, 0.8}) {
      const tnsr::I<double, 2, Frame::BlockLogical> point{{{-1.0, eta}}};
      const auto inv_jac = blocks[i].stationary_map().inv_jacobian(point);
      CHECK(std::isfinite(get<0, 0>(inv_jac)));
      CHECK(std::isfinite(get<0, 1>(inv_jac)));
      CHECK(get<1, 0>(inv_jac) == 0.0);
      CHECK(get<1, 1>(inv_jac) == 0.0);
    }
  }

  // The particle (center) is found in all three polar sectors
  const tnsr::I<double, 2, Frame::Inertial> particle{{{center, 0.}}};
  size_t num_blocks_with_particle = 0;
  for (size_t i = 0; i < 3; ++i) {
    const auto logical =
        block_logical_coordinates_single_point(particle, blocks[i]);
    if (logical.has_value()) {
      ++num_blocks_with_particle;
      CHECK(get<0>(*logical) == approx(-1.0));
    }
  }
  CHECK(num_blocks_with_particle == 3);

  // Every external face has a boundary condition, internal faces don't
  const auto boundary_conditions = creator.external_boundary_conditions();
  REQUIRE(boundary_conditions.size() == blocks.size());
  for (size_t i = 0; i < blocks.size(); ++i) {
    CAPTURE(blocks[i].name());
    CHECK(boundary_conditions[i].size() ==
          blocks[i].external_boundaries().size());
    for (const auto& direction : blocks[i].external_boundaries()) {
      CAPTURE(direction);
      CHECK(boundary_conditions[i].contains(direction));
    }
  }
  CHECK(make_creator(false, middle).external_boundary_conditions().empty());

  // The middle sector and the box-layer block outside it use the requested
  // angular map: on their shared face, cos(phi) (Cosine) or phi (Linear) is
  // affine in eta. The side sectors are always linear in phi.
  for (const size_t i : {size_t{1}, size_t{4}}) {
    CAPTURE(i);
    const double xi_face = i == 1 ? 1.0 : -1.0;
    for (const double eta : {-1.0, -0.5, 0.0, 0.3, 1.0}) {
      const tnsr::I<double, 2, Frame::BlockLogical> point{{{xi_face, eta}}};
      const auto x = blocks[i].stationary_map()(point);
      const double cos_phi = (get<0>(x) - center) / scale[0] / polar_radius;
      const double t = 0.5 * (eta + 1.0);
      if (middle == AngularDistribution::Cosine) {
        CHECK(cos_phi == approx(cos(0.25 * M_PI) +
                                t * (cos(0.75 * M_PI) - cos(0.25 * M_PI))));
      } else {
        CHECK(cos_phi == approx(cos(0.25 * M_PI + t * 0.5 * M_PI)));
      }
    }
  }

  test_serialization(domain);
}

void test_parse_errors() {
  INFO("Parse errors");
  CHECK_THROWS_WITH(
      (creators::HalfDiskPolar{
          5.0, box_half_length, center, scale, {{1.9, 5.}}, {{25., 50.}}, 1.,
          AngularDistribution::Linear, size_t{0}, size_t{4}}),
      Catch::Matchers::ContainsSubstring(
          "BoxHalfLength must be larger than PolarRadius"));
  CHECK_THROWS_WITH(
      (creators::HalfDiskPolar{
          polar_radius, box_half_length, center, scale, {{1.9, 6.5}},
          {{25., 50.}}, 1., AngularDistribution::Linear, size_t{0},
          size_t{4}}),
      Catch::Matchers::ContainsSubstring("InnerStripBounds"));
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Domain.Creators.HalfDiskPolar", "[Domain][Unit]") {
  domain::creators::register_derived_with_charm();
  test_layout(AngularDistribution::Linear);
  test_layout(AngularDistribution::Cosine);
  test_parse_errors();
}
}  // namespace domain
