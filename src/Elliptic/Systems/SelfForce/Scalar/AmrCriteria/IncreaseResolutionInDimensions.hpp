// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <pup.h>
#include <string>
#include <vector>

#include "Domain/Amr/Flag.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Options/String.hpp"
#include "Parallel/GlobalCache.hpp"
#include "ParallelAlgorithms/Amr/Criteria/Criterion.hpp"
#include "ParallelAlgorithms/Amr/Criteria/Type.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

namespace ScalarSelfForce::AmrCriteria {

/*!
 * \brief Uniform p-refinement like `amr::Criteria::IncreaseResolution`, but
 * only in selected logical dimensions within selected blocks
 *
 * In the blocks (or block groups) listed in `Blocks`, the number of grid points
 * is increased by one in each logical dimension d with
 * `IncreaseInDimensions[d] = True`, and left unchanged in the others. In all
 * other blocks the number of grid points is increased by one in every
 * dimension, exactly like `IncreaseResolution` (so this criterion replaces it).
 *
 * Example: in a `HalfDiskPolar` domain, `Blocks: [PolarLayer]` with
 * `IncreaseInDimensions: [True, False]` p-refines the polar sectors only
 * radially and keeps their angular resolution at its initial value.
 */
class IncreaseResolutionInDimensions : public amr::Criterion {
 public:
  struct Blocks {
    using type = std::vector<std::string>;
    static constexpr Options::String help = {
        "Blocks or block groups in which only the dimensions selected by "
        "'IncreaseInDimensions' are p-refined. All other blocks are p-refined "
        "in every dimension."};
  };

  struct IncreaseInDimensions {
    using type = std::array<bool, 2>;
    static constexpr Options::String help = {
        "For each logical dimension [xi, eta]: whether to increase the number "
        "of grid points in the selected 'Blocks'."};
  };

  using options = tmpl::list<Blocks, IncreaseInDimensions>;

  static constexpr Options::String help = {
      "Uniformly increases the number of grid points by one, but only in "
      "selected dimensions within selected blocks."};

  IncreaseResolutionInDimensions() = default;
  IncreaseResolutionInDimensions(std::vector<std::string> blocks,
                                 const std::array<bool, 2>& increase);

  /// \cond
  explicit IncreaseResolutionInDimensions(CkMigrateMessage* msg)
      : Criterion(msg) {}
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(IncreaseResolutionInDimensions);  // NOLINT
  /// \endcond

  amr::Criteria::Type type() override { return amr::Criteria::Type::p; }

  std::string observation_name() override {
    return "IncreaseResolutionInDimensions";
  }

  using argument_tags = tmpl::list<domain::Tags::Domain<2>>;
  using compute_tags_for_observation_box = tmpl::list<>;

  template <typename Metavariables>
  std::array<amr::Flag, 2> operator()(
      const Domain<2>& domain, Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ElementId<2>& element_id) const {
    return impl(domain, element_id);
  }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) override;

 private:
  std::array<amr::Flag, 2> impl(const Domain<2>& domain,
                                const ElementId<2>& element_id) const;

  std::vector<std::string> blocks_{};
  std::array<bool, 2> increase_{};
};

}  // namespace ScalarSelfForce::AmrCriteria
