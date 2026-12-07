// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Elliptic/Systems/SelfForce/Scalar/AmrCriteria/RefineAtPuncture.hpp"

#include <array>
#include <cstddef>
#include <string>

#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/Amr/Flag.hpp"
#include "Domain/BlockLogicalCoordinates.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementLogicalCoordinates.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/AnalyticData/CircularOrbit.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/MakeArray.hpp"

namespace ScalarSelfForce::AmrCriteria {

namespace detail {
bool element_contains_puncture(
    const elliptic::analytic_data::Background& background,
    const Domain<2>& domain, const ElementId<2>& element_id,
    const std::string& criterion_name) {
  const auto circular_orbit_ptr =
      dynamic_cast<const ScalarSelfForce::AnalyticData::CircularOrbit*>(
          &background);
  if (circular_orbit_ptr == nullptr) {
    ERROR(criterion_name << " only works with 'CircularOrbit'. "
                            "See ScalarSelfForce::AmrCriteria::"
                         << criterion_name << " for details.");
  }
  const auto puncture_position = circular_orbit_ptr->puncture_position();
  const auto& block = domain.blocks()[element_id.block_id()];
  // Check if the puncture is in the block
  auto block_logical_coords =
      block_logical_coordinates_single_point(puncture_position, block);
  if (not block_logical_coords.has_value()) {
    return false;
  }
  // Snap to center of the block to avoid asymmetric refinement from round-off
  // error for the usual case where the puncture is at the center of a block.
  for (size_t d = 0; d < 2; ++d) {
    if (abs(block_logical_coords->get(d)) < 1e-10) {
      block_logical_coords->get(d) = 0.;
    }
  }
  return element_logical_coordinates(*block_logical_coords, element_id)
      .has_value();
}
}  // namespace detail

std::array<amr::Flag, 2> RefineAtPuncture::impl(
    const elliptic::analytic_data::Background& background,
    const Domain<2>& domain, const ElementId<2>& element_id) {
  // Split (h-refine) the element if it contains the puncture
  return make_array<2>(
      detail::element_contains_puncture(background, domain, element_id,
                                        "RefineAtPuncture")
          ? amr::Flag::Split
          : amr::Flag::DoNothing);
}

PUP::able::PUP_ID RefineAtPuncture::my_PUP_ID = 0;  // NOLINT

}  // namespace ScalarSelfForce::AmrCriteria
