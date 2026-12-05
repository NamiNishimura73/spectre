// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Elliptic/Systems/SelfForce/Scalar/AmrCriteria/IncreaseResolutionInDimensions.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <utility>
#include <vector>

#include "Domain/Amr/Flag.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/BlockGroups.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeArray.hpp"

namespace ScalarSelfForce::AmrCriteria {

IncreaseResolutionInDimensions::IncreaseResolutionInDimensions(
    std::vector<std::string> blocks, const std::array<bool, 2>& increase)
    : blocks_(std::move(blocks)), increase_(increase) {}

std::array<amr::Flag, 2> IncreaseResolutionInDimensions::impl(
    const Domain<2>& domain, const ElementId<2>& element_id) const {
  // Resolve block and group names to block IDs. This is cheap (a few blocks)
  // and avoids storing domain information in the criterion.
  std::vector<std::string> all_block_names{};
  all_block_names.reserve(domain.blocks().size());
  for (const auto& block : domain.blocks()) {
    all_block_names.push_back(block.name());
  }
  std::vector<size_t> selected_block_ids{};
  try {
    selected_block_ids = domain::block_ids_from_names(
        blocks_, all_block_names, domain.block_groups());
  } catch (const std::exception& error) {
    ERROR("Invalid 'Blocks' in IncreaseResolutionInDimensions: "
          << error.what());
  }
  if (std::find(selected_block_ids.begin(), selected_block_ids.end(),
                element_id.block_id()) == selected_block_ids.end()) {
    return make_array<2>(amr::Flag::IncreaseResolution);
  }
  std::array<amr::Flag, 2> flags{};
  for (size_t d = 0; d < 2; ++d) {
    gsl::at(flags, d) = gsl::at(increase_, d) ? amr::Flag::IncreaseResolution
                                               : amr::Flag::DoNothing;
  }
  return flags;
}

void IncreaseResolutionInDimensions::pup(PUP::er& p) {
  Criterion::pup(p);
  p | blocks_;
  p | increase_;
}

PUP::able::PUP_ID IncreaseResolutionInDimensions::my_PUP_ID = 0;  // NOLINT

}  // namespace ScalarSelfForce::AmrCriteria
