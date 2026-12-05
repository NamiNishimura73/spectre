// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/CoordinateMaps/PolarSector.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <pup.h>
#include <pup_stl.h>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/MakeWithValue.hpp"

namespace domain::CoordinateMaps {

PolarSector::PolarSector(const double inner_radius, const double outer_radius,
                         const double phi0, const double phi1,
                         const std::array<double, 2>& center,
                         const std::array<double, 2>& scale)
    : inner_radius_(inner_radius),
      outer_radius_(outer_radius),
      phi0_(phi0),
      phi1_(phi1),
      center_(center),
      scale_(scale) {
  if (inner_radius_ < 0.0) {
    ERROR("The inner radius of a PolarSector must be non-negative, but is "
          << inner_radius_);
  }
  if (outer_radius_ <= inner_radius_) {
    ERROR("The outer radius of a PolarSector ("
          << outer_radius_ << ") must be larger than the inner radius ("
          << inner_radius_ << ").");
  }
  if (phi1_ <= phi0_ or phi1_ - phi0_ > 2.0 * M_PI) {
    ERROR("A PolarSector needs phi0 < phi1 <= phi0 + 2 pi, but phi0 = "
          << phi0_ << " and phi1 = " << phi1_);
  }
  if (scale_[0] <= 0.0 or scale_[1] <= 0.0) {
    ERROR("The scale factors of a PolarSector must be positive.");
  }
}

template <typename T>
std::array<T, 2> PolarSector::operator()(
    const std::array<T, 2>& source_coords) const {
  const T rho = inner_radius_ + 0.5 * (source_coords[0] + 1.0) *
                                    (outer_radius_ - inner_radius_);
  const T phi = phi0_ + 0.5 * (source_coords[1] + 1.0) * (phi1_ - phi0_);
  return {{center_[0] + scale_[0] * rho * cos(phi),
           center_[1] + scale_[1] * rho * sin(phi)}};
}

std::optional<std::array<double, 2>> PolarSector::inverse(
    const std::array<double, 2>& target_coords) const {
  const double x = (target_coords[0] - center_[0]) / scale_[0];
  const double y = (target_coords[1] - center_[1]) / scale_[1];
  const double rho = std::hypot(x, y);
  const double xi =
      2.0 * (rho - inner_radius_) / (outer_radius_ - inner_radius_) - 1.0;
  if (rho == 0.0) {
    // The center: any angle. Pick the middle of the sector so every sector
    // touching the center reports it as inside.
    return std::array{xi, 0.0};
  }
  // Choose the branch of the angle closest to the middle of the sector, so
  // that e.g. y = -0.0 at the negative x axis gives pi, not -pi.
  const double phi_mid = 0.5 * (phi0_ + phi1_);
  double phi = std::atan2(y, x);
  phi += 2.0 * M_PI * std::round((phi_mid - phi) / (2.0 * M_PI));
  const double eta = 2.0 * (phi - phi0_) / (phi1_ - phi0_) - 1.0;
  return std::array{xi, eta};
}

template <typename T>
tnsr::Ij<T, 2, Frame::NoFrame> PolarSector::jacobian(
    const std::array<T, 2>& source_coords) const {
  const double drho_dxi = 0.5 * (outer_radius_ - inner_radius_);
  const double dphi_deta = 0.5 * (phi1_ - phi0_);
  const T rho = inner_radius_ + (source_coords[0] + 1.0) * drho_dxi;
  const T phi = phi0_ + (source_coords[1] + 1.0) * dphi_deta;
  const T cos_phi = cos(phi);
  const T sin_phi = sin(phi);
  tnsr::Ij<T, 2, Frame::NoFrame> jac{make_with_value<T>(source_coords[0], 0.)};
  get<0, 0>(jac) = scale_[0] * drho_dxi * cos_phi;
  get<0, 1>(jac) = -scale_[0] * dphi_deta * rho * sin_phi;
  get<1, 0>(jac) = scale_[1] * drho_dxi * sin_phi;
  get<1, 1>(jac) = scale_[1] * dphi_deta * rho * cos_phi;
  return jac;
}

template <typename T>
tnsr::Ij<T, 2, Frame::NoFrame> PolarSector::inv_jacobian(
    const std::array<T, 2>& source_coords) const {
  const double drho_dxi = 0.5 * (outer_radius_ - inner_radius_);
  const double dphi_deta = 0.5 * (phi1_ - phi0_);
  const T rho = inner_radius_ + (source_coords[0] + 1.0) * drho_dxi;
  const T phi = phi0_ + (source_coords[1] + 1.0) * dphi_deta;
  const T cos_phi = cos(phi);
  const T sin_phi = sin(phi);
  tnsr::Ij<T, 2, Frame::NoFrame> inv_jac{
      make_with_value<T>(source_coords[0], 0.)};
  // Written out analytically (rather than inverting the Jacobian) so that the
  // xi row stays finite where rho = 0. The eta row diverges like 1 / rho; at
  // rho = 0 exactly (the collapsed face) it is undefined and set to zero, since
  // SpECTRE traps division by zero (see the class documentation).
  T inv_rho = make_with_value<T>(rho, 0.);
  for (size_t i = 0; i < get_size(rho); ++i) {
    if (get_element(rho, i) != 0.0) {
      get_element(inv_rho, i) = 1.0 / get_element(rho, i);
    }
  }
  get<0, 0>(inv_jac) = cos_phi / (scale_[0] * drho_dxi);
  get<0, 1>(inv_jac) = sin_phi / (scale_[1] * drho_dxi);
  get<1, 0>(inv_jac) = -sin_phi * inv_rho / (scale_[0] * dphi_deta);
  get<1, 1>(inv_jac) = cos_phi * inv_rho / (scale_[1] * dphi_deta);
  return inv_jac;
}

void PolarSector::pup(PUP::er& p) {
  size_t version = 0;
  p | version;
  // Remember to increment the version number when making changes to this
  // function. Retain support for unpacking data written by previous versions
  // whenever possible. See `Domain` docs for details.
  p | inner_radius_;
  p | outer_radius_;
  p | phi0_;
  p | phi1_;
  p | center_;
  p | scale_;
}

bool operator==(const PolarSector& lhs, const PolarSector& rhs) {
  return lhs.inner_radius_ == rhs.inner_radius_ and
         lhs.outer_radius_ == rhs.outer_radius_ and lhs.phi0_ == rhs.phi0_ and
         lhs.phi1_ == rhs.phi1_ and lhs.center_ == rhs.center_ and
         lhs.scale_ == rhs.scale_;
}

bool operator!=(const PolarSector& lhs, const PolarSector& rhs) {
  return not(lhs == rhs);
}

#define DTYPE(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATE(_, data)                                                \
  template std::array<DTYPE(data), 2> PolarSector::operator()(              \
      const std::array<DTYPE(data), 2>& source_coords) const;               \
  template tnsr::Ij<DTYPE(data), 2, Frame::NoFrame> PolarSector::jacobian(  \
      const std::array<DTYPE(data), 2>& source_coords) const;               \
  template tnsr::Ij<DTYPE(data), 2, Frame::NoFrame>                         \
  PolarSector::inv_jacobian(const std::array<DTYPE(data), 2>& source_coords) \
      const;

GENERATE_INSTANTIATIONS(INSTANTIATE, (double, DataVector))

#undef INSTANTIATE
#undef DTYPE
}  // namespace domain::CoordinateMaps
