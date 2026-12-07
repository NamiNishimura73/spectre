// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/ObservationBox.hpp"
#include "Domain/Amr/Flag.hpp"
#include "Domain/CoordinateMaps/PolarSector.hpp"
#include "Domain/Creators/HalfDiskPolar.hpp"
#include "Domain/Creators/Rectilinear.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/AmrCriteria/RefineAtPunctureInDimensions.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/AnalyticData/CircularOrbit.hpp"
#include "Framework/TestCreation.hpp"
#include "Framework/TestHelpers.hpp"
#include "Options/Protocols/FactoryCreation.hpp"
#include "Parallel/GlobalCache.hpp"
#include "ParallelAlgorithms/Amr/Criteria/Criterion.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"
#include "Utilities/MakeArray.hpp"
#include "Utilities/Serialization/RegisterDerivedClassesWithCharm.hpp"
#include "Utilities/Serialization/Serialize.hpp"
#include "Utilities/TMPL.hpp"

namespace ScalarSelfForce::AmrCriteria {
namespace {

struct Metavariables {
  static constexpr size_t volume_dim = 2;
  using component_list = tmpl::list<>;
  using const_global_cache_tags = tmpl::list<>;
  struct factory_creation
      : tt::ConformsTo<Options::protocols::FactoryCreation> {
    using factory_classes = tmpl::map<tmpl::pair<
        amr::Criterion,
        tmpl::list<ScalarSelfForce::AmrCriteria::RefineAtPunctureInDimensions>>>;
  };
};

using background_tag =
    elliptic::Tags::Background<elliptic::analytic_data::Background>;
using BoxType =
    db::DataBox<tmpl::list<background_tag, domain::Tags::Domain<2>>>;

std::unique_ptr<elliptic::analytic_data::Background> circular_orbit(
    const double orbital_radius) {
  return std::make_unique<ScalarSelfForce::AnalyticData::CircularOrbit>(
      1.0, 0.5, orbital_radius, 1,
      std::make_optional(std::array<double, 4>{5., 5., 25., 25.}), true,
      false);
}

void test_rectangle(const RefineAtPunctureInDimensions& criterion) {
  INFO("Rectangle, puncture inside an element");
  const domain::creators::Rectangle domain_creator{
      {{10., 0.}}, {{15., 1.}}, {{2, 2}}, {{3, 3}}, {{false, false}}};
  auto databox = db::create<tmpl::list<background_tag, domain::Tags::Domain<2>>>(
      circular_orbit(13.), domain_creator.create_domain());
  const ObservationBox<tmpl::list<>, BoxType> box{make_not_null(&databox)};
  Parallel::GlobalCache<Metavariables> empty_cache{};
  CHECK(criterion.evaluate(box, empty_cache,
                           ElementId<2>{0, {{{2, 2}, {2, 0}}}}) ==
        std::array{amr::Flag::Split, amr::Flag::DoNothing});
  CHECK(criterion.evaluate(box, empty_cache,
                           ElementId<2>{0, {{{2, 1}, {2, 0}}}}) ==
        make_array<2>(amr::Flag::DoNothing));
}

void test_half_disk_polar(const RefineAtPunctureInDimensions& criterion) {
  INFO("HalfDiskPolar: puncture at the collapsed center of the polar sectors");
  // Blocks 0-2: polar sectors, 3-5: box layer, 6: D1Box, 7-14: strips
  const domain::creators::HalfDiskPolar creator{
      1.5, 4.465, 10., {{0.8958, 0.1}}, {{1.866025403784, 5.}},
      {{25., 50.}}, 1., domain::CoordinateMaps::AngularDistribution::Cosine,
      size_t{0}, size_t{4}};
  auto databox = db::create<tmpl::list<background_tag, domain::Tags::Domain<2>>>(
      circular_orbit(10.), creator.create_domain());
  const ObservationBox<tmpl::list<>, BoxType> box{make_not_null(&databox)};
  Parallel::GlobalCache<Metavariables> empty_cache{};
  for (size_t block_id = 0; block_id < 3; ++block_id) {
    CAPTURE(block_id);
    // Innermost ring at several radial refinement levels: split radially only
    for (size_t level = 0; level < 5; ++level) {
      CAPTURE(level);
      CHECK(criterion.evaluate(box, empty_cache,
                               ElementId<2>{block_id, {{{level, 0}, {0, 0}}}}) ==
            std::array{amr::Flag::Split, amr::Flag::DoNothing});
    }
    // Outer rings do not contain the puncture
    for (const size_t index : {1_st, 2_st, 3_st}) {
      CHECK(criterion.evaluate(box, empty_cache,
                               ElementId<2>{block_id, {{{2, index}, {0, 0}}}}) ==
            make_array<2>(amr::Flag::DoNothing));
    }
  }
  for (size_t block_id = 3; block_id < 15; ++block_id) {
    CAPTURE(block_id);
    CHECK(criterion.evaluate(box, empty_cache,
                             ElementId<2>{block_id, {{{0, 0}, {0, 0}}}}) ==
          make_array<2>(amr::Flag::DoNothing));
  }
}

}  // namespace

SPECTRE_TEST_CASE("Unit.ScalarSelfForce.AmrCriteria.RefineAtPunctureInDimensions",
                  "[Unit][ParallelAlgorithms]") {
  register_factory_classes_with_charm<Metavariables>();
  const auto created =
      TestHelpers::test_creation<std::unique_ptr<amr::Criterion>,
                                 Metavariables>(
          "RefineAtPunctureInDimensions:\n"
          "  SplitInDimensions: [True, False]");
  REQUIRE(dynamic_cast<const RefineAtPunctureInDimensions*>(created.get()) !=
          nullptr);
  const auto criterion = serialize_and_deserialize(
      dynamic_cast<const RefineAtPunctureInDimensions&>(*created));
  test_rectangle(criterion);
  test_half_disk_polar(criterion);
}

}  // namespace ScalarSelfForce::AmrCriteria
