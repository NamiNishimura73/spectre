// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/ObservationBox.hpp"
#include "Domain/Amr/Flag.hpp"
#include "Domain/Creators/HalfDiskPolar.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/AmrCriteria/IncreaseResolutionInDimensions.hpp"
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
    using factory_classes =
        tmpl::map<tmpl::pair<amr::Criterion,
                             tmpl::list<IncreaseResolutionInDimensions>>>;
  };
};

Domain<2> make_domain() {
  // HalfDiskPolar blocks: 0-2 PolarLayer, 3-5 BoxLayer, 6 D1Box, 7-14 strips
  const domain::creators::HalfDiskPolar creator{
      1.5, 4.465, 10., {{0.8958, 0.1}}, {{1.866025403784, 5.}},
      {{25., 50.}}, 1., domain::CoordinateMaps::AngularDistribution::Linear,
      size_t{0}, size_t{4}};
  return creator.create_domain();
}

std::array<amr::Flag, 2> evaluate(const amr::Criterion& criterion,
                                  const size_t block_id) {
  auto databox =
      db::create<tmpl::list<domain::Tags::Domain<2>>>(make_domain());
  const ObservationBox<tmpl::list<>,
                       db::DataBox<tmpl::list<domain::Tags::Domain<2>>>>
      box{make_not_null(&databox)};
  Parallel::GlobalCache<Metavariables> empty_cache{};
  return criterion.evaluate(box, empty_cache,
                            ElementId<2>{block_id, {{{1, 0}, {0, 0}}}});
}

void test_criterion() {
  const auto created =
      TestHelpers::test_creation<std::unique_ptr<amr::Criterion>,
                                 Metavariables>(
          "IncreaseResolutionInDimensions:\n"
          "  Blocks: [PolarLayer, D1Box]\n"
          "  IncreaseInDimensions: [True, False]");
  REQUIRE(dynamic_cast<const IncreaseResolutionInDimensions*>(created.get()) !=
          nullptr);
  const auto criterion = serialize_and_deserialize(
      dynamic_cast<const IncreaseResolutionInDimensions&>(*created));

  const std::array<amr::Flag, 2> selected{
      {amr::Flag::IncreaseResolution, amr::Flag::DoNothing}};
  const auto everywhere = make_array<2>(amr::Flag::IncreaseResolution);
  // Selected via the group name
  for (const size_t block_id : {0_st, 1_st, 2_st}) {
    CAPTURE(block_id);
    CHECK(evaluate(criterion, block_id) == selected);
  }
  // Selected via the block name
  CHECK(evaluate(criterion, 6) == selected);
  // Not selected: p-refined in every dimension
  for (const size_t block_id : {3_st, 4_st, 5_st, 7_st, 10_st, 14_st}) {
    CAPTURE(block_id);
    CHECK(evaluate(criterion, block_id) == everywhere);
  }

  // Freezing both dimensions
  const IncreaseResolutionInDimensions frozen{{"BoxLayer"}, {{false, false}}};
  CHECK(evaluate(frozen, 4) == make_array<2>(amr::Flag::DoNothing));
  CHECK(evaluate(frozen, 0) == everywhere);

  // Unknown block names
  const IncreaseResolutionInDimensions unknown{{"Core"}, {{true, false}}};
  CHECK_THROWS_WITH(evaluate(unknown, 0),
                    Catch::Matchers::ContainsSubstring("Invalid 'Blocks'"));
}

}  // namespace

SPECTRE_TEST_CASE("Unit.ScalarSelfForce.AmrCriteria.IncreaseResolutionInDims",
                  "[Unit][ParallelAlgorithms]") {
  register_factory_classes_with_charm<Metavariables>();
  test_criterion();
}

}  // namespace ScalarSelfForce::AmrCriteria
