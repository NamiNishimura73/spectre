// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Elliptic/Systems/SelfForce/Scalar/BoundaryConditions/EquatorialSymmetry.hpp"

#include "DataStructures/ComplexDataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/Gsl.hpp"

namespace ScalarSelfForce::BoundaryConditions {

EquatorialSymmetry::EquatorialSymmetry(CkMigrateMessage* m) : Base(m) {}

void EquatorialSymmetry::apply(
    const gsl::not_null<Scalar<ComplexDataVector>*> /*field*/,
    const gsl::not_null<Scalar<ComplexDataVector>*> n_dot_field_gradient,
    const tnsr::i<ComplexDataVector, 2>& /*deriv_field*/) const {
  // Zero normal flux <=> d/dz u = 0 at the equator, for every m
  get(*n_dot_field_gradient) = 0.;
}

void EquatorialSymmetry::apply_linearized(
    const gsl::not_null<Scalar<ComplexDataVector>*> field_correction,
    const gsl::not_null<Scalar<ComplexDataVector>*>
        n_dot_field_gradient_correction,
    const tnsr::i<ComplexDataVector, 2>& deriv_field_correction) const {
  // Homogeneous condition, so the linearization is identical
  apply(field_correction, n_dot_field_gradient_correction,
        deriv_field_correction);
}

bool operator==(const EquatorialSymmetry& /*lhs*/,
                const EquatorialSymmetry& /*rhs*/) {
  return true;
}

bool operator!=(const EquatorialSymmetry& lhs, const EquatorialSymmetry& rhs) {
  return not(lhs == rhs);
}

PUP::able::PUP_ID EquatorialSymmetry::my_PUP_ID = 0;  // NOLINT

}  // namespace ScalarSelfForce::BoundaryConditions
