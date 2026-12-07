// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <pup.h>
#include <string>

#include "Domain/Amr/Flag.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Tags.hpp"
#include "Elliptic/Tags.hpp"
#include "Options/String.hpp"
#include "Parallel/GlobalCache.hpp"
#include "ParallelAlgorithms/Amr/Criteria/Criterion.hpp"
#include "ParallelAlgorithms/Amr/Criteria/Type.hpp"
#include "PointwiseFunctions/InitialDataUtilities/Background.hpp"
#include "Utilities/Serialization/CharmPupable.hpp"
#include "Utilities/TMPL.hpp"

namespace ScalarSelfForce::AmrCriteria {

/*!
 * \brief h-refine (split) elements containing the puncture, but only in
 * selected logical dimensions
 *
 * Like `RefineAtPuncture`, but an element containing the puncture is split
 * only in the logical dimensions d with `SplitInDimensions[d] = True` (and
 * left unchanged in the others).
 *
 * Example: in a `HalfDiskPolar` domain the puncture sits at the collapsed
 * center of the polar sectors, \f$(\xi, \eta) = (-1, 0)\f$, so the elements
 * containing it are the innermost rings. `SplitInDimensions: [True, False]`
 * halves these rings radially in every AMR iteration (a geometric mesh toward
 * the puncture) without splitting them in angle. Combine it with a p-criterion
 * that keeps the polar resolution fixed (e.g. `IncreaseResolutionInDimensions`
 * with `IncreaseInDimensions: [False, False]` for the polar layer).
 */
class RefineAtPunctureInDimensions : public amr::Criterion {
 public:
  struct SplitInDimensions {
    using type = std::array<bool, 2>;
    static constexpr Options::String help = {
        "For each logical dimension [xi, eta]: whether to split elements that "
        "contain the puncture in this dimension."};
  };

  using options = tmpl::list<SplitInDimensions>;

  static constexpr Options::String help = {
      "h-refine (split) elements containing the puncture, only in selected "
      "logical dimensions."};

  RefineAtPunctureInDimensions() = default;
  explicit RefineAtPunctureInDimensions(const std::array<bool, 2>& split);

  /// \cond
  explicit RefineAtPunctureInDimensions(CkMigrateMessage* msg)
      : Criterion(msg) {}
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(RefineAtPunctureInDimensions);  // NOLINT
  /// \endcond

  amr::Criteria::Type type() override { return amr::Criteria::Type::h; }

  std::string observation_name() override {
    return "RefineAtPunctureInDimensions";
  }

  using argument_tags = tmpl::list<
      elliptic::Tags::Background<elliptic::analytic_data::Background>,
      domain::Tags::Domain<2>>;
  using compute_tags_for_observation_box = tmpl::list<>;

  template <typename Metavariables>
  std::array<amr::Flag, 2> operator()(
      const elliptic::analytic_data::Background& background,
      const Domain<2>& domain, Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ElementId<2>& element_id) const {
    return impl(background, domain, element_id);
  }

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p) override;

 private:
  std::array<amr::Flag, 2> impl(
      const elliptic::analytic_data::Background& background,
      const Domain<2>& domain, const ElementId<2>& element_id) const;

  std::array<bool, 2> split_{};
};

}  // namespace ScalarSelfForce::AmrCriteria
