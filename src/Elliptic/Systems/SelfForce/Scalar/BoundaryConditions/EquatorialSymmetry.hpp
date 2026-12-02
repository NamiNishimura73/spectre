// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "DataStructures/ComplexDataVector.hpp"
#include "DataStructures/Tensor/TypeAliases.hpp"
#include "Elliptic/BoundaryConditions/BoundaryCondition.hpp"
#include "Elliptic/BoundaryConditions/BoundaryConditionType.hpp"
#include "Options/String.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/TMPL.hpp"

namespace ScalarSelfForce::BoundaryConditions {

/*!
 * \brief Equatorial reflection-symmetry boundary condition at $z=\cos\theta=0$.
 *
 * For a circular equatorial orbit in Kerr, the field $u_m = \Psi_m /
 * \sin^{|m|}\theta$ is even in $z$ for every $m$. Restricting the domain to
 * $z \in [0, 1]$ therefore requires a homogeneous Neumann condition at $z=0$:
 * \begin{align}
 *   n_i F^i = 0 \quad \Leftrightarrow \quad \partial_z u_m = 0 \text{,}
 * \end{align}
 * where the equivalence holds because the flux is diagonal and
 * $\alpha_z \propto (1 - z^2) \neq 0$ at $z = 0$. This is independent of $m$.
 *
 * Only use this with `ImposeEquatorialSymmetry: False` (coordinate $z$, not
 * $\cos^2\theta$).
 */
class EquatorialSymmetry
    : public elliptic::BoundaryConditions::BoundaryCondition<2> {
 private:
  using Base = elliptic::BoundaryConditions::BoundaryCondition<2>;

 public:
  static constexpr Options::String help =
      "Equatorial reflection symmetry at cos(theta)=0: imposes zero normal "
      "flux (homogeneous Neumann) for all m.";
  using options = tmpl::list<>;

  EquatorialSymmetry() = default;
  EquatorialSymmetry(const EquatorialSymmetry&) = default;
  EquatorialSymmetry& operator=(const EquatorialSymmetry&) = default;
  EquatorialSymmetry(EquatorialSymmetry&&) = default;
  EquatorialSymmetry& operator=(EquatorialSymmetry&&) = default;
  ~EquatorialSymmetry() override = default;

  /// \cond
  explicit EquatorialSymmetry(CkMigrateMessage* m);
  using PUP::able::register_constructor;
  WRAPPED_PUPable_decl_template(EquatorialSymmetry);
  /// \endcond

  std::unique_ptr<domain::BoundaryConditions::BoundaryCondition> get_clone()
      const override {
    return std::make_unique<EquatorialSymmetry>(*this);
  }

  std::vector<elliptic::BoundaryConditionType> boundary_condition_types()
      const override {
    return {elliptic::BoundaryConditionType::Neumann};
  }

  using argument_tags = tmpl::list<>;
  using volume_tags = tmpl::list<>;

  void apply(gsl::not_null<Scalar<ComplexDataVector>*> field,
             gsl::not_null<Scalar<ComplexDataVector>*> n_dot_field_gradient,
             const tnsr::i<ComplexDataVector, 2>& deriv_field) const;

  using argument_tags_linearized = tmpl::list<>;
  using volume_tags_linearized = tmpl::list<>;

  void apply_linearized(
      gsl::not_null<Scalar<ComplexDataVector>*> field_correction,
      gsl::not_null<Scalar<ComplexDataVector>*> n_dot_field_gradient_correction,
      const tnsr::i<ComplexDataVector, 2>& deriv_field_correction) const;

 private:
  friend bool operator==(const EquatorialSymmetry& lhs,
                         const EquatorialSymmetry& rhs);
};

bool operator!=(const EquatorialSymmetry& lhs, const EquatorialSymmetry& rhs);

}  // namespace ScalarSelfForce::BoundaryConditions
