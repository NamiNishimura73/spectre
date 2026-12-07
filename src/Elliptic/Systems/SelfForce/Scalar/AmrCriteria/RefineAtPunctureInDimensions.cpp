// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Elliptic/Systems/SelfForce/Scalar/AmrCriteria/RefineAtPunctureInDimensions.hpp"

#include <array>
#include <cstddef>
#include <pup.h>
#include <pup_stl.h>

#include "Domain/Amr/Flag.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/AmrCriteria/RefineAtPuncture.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeArray.hpp"

namespace ScalarSelfForce::AmrCriteria {

RefineAtPunctureInDimensions::RefineAtPunctureInDimensions(
    const std::array<bool, 2>& split)
    : split_(split) {}

std::array<amr::Flag, 2> RefineAtPunctureInDimensions::impl(
    const elliptic::analytic_data::Background& background,
    const Domain<2>& domain, const ElementId<2>& element_id) const {
  if (not detail::element_contains_puncture(background, domain, element_id,
                                            "RefineAtPunctureInDimensions")) {
    return make_array<2>(amr::Flag::DoNothing);
  }
  std::array<amr::Flag, 2> flags{};
  for (size_t d = 0; d < 2; ++d) {
    gsl::at(flags, d) =
        gsl::at(split_, d) ? amr::Flag::Split : amr::Flag::DoNothing;
  }
  return flags;
}

void RefineAtPunctureInDimensions::pup(PUP::er& p) {
  Criterion::pup(p);
  p | split_;
}

PUP::able::PUP_ID RefineAtPunctureInDimensions::my_PUP_ID = 0;  // NOLINT

}  // namespace ScalarSelfForce::AmrCriteria
