// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/CoordinateMaps/PolarSector.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <ostream>
#include <pup.h>
#include <pup_stl.h>
#include <string>
#include <utility>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ContainerHelpers.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Options/Options.hpp"
#include "Options/ParseError.hpp"
#include "Options/ParseOptions.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/MakeWithValue.hpp"

namespace domain::CoordinateMaps {

std::ostream& operator<<(std::ostream& os,
                         const AngularDistribution distribution) {
  switch (distribution) {
    case AngularDistribution::Linear:
      return os << "Linear";
    case AngularDistribution::Cosine:
      return os << "Cosine";
    default:
      ERROR("Unknown AngularDistribution");
  }
}

namespace {
// cos(phi), sin(phi) and dphi/deta at the angular logical coordinate eta.
// Linear: phi = phi0 + (1 + eta) (phi1 - phi0) / 2, dphi/deta constant.
// Cosine: cos(phi) = c0 + (1 + eta) (c1 - c0) / 2 with sin(phi) >= 0, so
// dphi/deta = -(dc/deta) / sin(phi). With this pointwise dphi/deta the
// Jacobian and inverse Jacobian take the same form for both distributions.
template <typename T>
struct Angle {
  T cos_phi;
  T sin_phi;
  T dphi_deta;
};

template <typename T>
Angle<T> angle(const T& eta, const double phi0, const double phi1,
               const AngularDistribution distribution) {
  if (distribution == AngularDistribution::Linear) {
    const double dphi_deta = 0.5 * (phi1 - phi0);
    const T phi = phi0 + (eta + 1.0) * dphi_deta;
    return {cos(phi), sin(phi), make_with_value<T>(eta, dphi_deta)};
  }
  const double c0 = cos(phi0);
  const double dc_deta = 0.5 * (cos(phi1) - c0);
  T cos_phi = c0 + (eta + 1.0) * dc_deta;
  T sin_phi = sqrt(1.0 - square(cos_phi));
  T dphi_deta = -dc_deta / sin_phi;
  return {std::move(cos_phi), std::move(sin_phi), std::move(dphi_deta)};
}
}  // namespace

PolarSector::PolarSector(const double inner_radius, const double outer_radius,
                         const double phi0, const double phi1,
                         const std::array<double, 2>& center,
                         const std::array<double, 2>& scale,
                         const AngularDistribution angular_distribution)
    : inner_radius_(inner_radius),
      outer_radius_(outer_radius),
      phi0_(phi0),
      phi1_(phi1),
      center_(center),
      scale_(scale),
      angular_distribution_(angular_distribution) {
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
  if (angular_distribution_ == AngularDistribution::Cosine and
      (phi0_ <= 0.0 or phi1_ >= M_PI)) {
    ERROR("A PolarSector with a Cosine angular distribution needs "
          "0 < phi0 < phi1 < pi (the map degenerates where sin(phi) = 0), "
          "but phi0 = "
          << phi0_ << " and phi1 = " << phi1_);
  }
}

template <typename T>
std::array<T, 2> PolarSector::operator()(
    const std::array<T, 2>& source_coords) const {
  const T rho = inner_radius_ + 0.5 * (source_coords[0] + 1.0) *
                                    (outer_radius_ - inner_radius_);
  const auto ang = angle(source_coords[1], phi0_, phi1_, angular_distribution_);
  return {{center_[0] + scale_[0] * rho * ang.cos_phi,
           center_[1] + scale_[1] * rho * ang.sin_phi}};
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
  if (angular_distribution_ == AngularDistribution::Linear) {
    const double eta = 2.0 * (phi - phi0_) / (phi1_ - phi0_) - 1.0;
    return std::array{xi, eta};
  }
  // Cosine: cos(phi) does not distinguish y from -y, so points below the
  // x-axis are not in the (upper half plane) sector
  if (phi < 0.0 or phi > M_PI) {
    return std::nullopt;
  }
  const double c0 = cos(phi0_);
  const double eta = 2.0 * (x / rho - c0) / (cos(phi1_) - c0) - 1.0;
  return std::array{xi, eta};
}

template <typename T>
tnsr::Ij<T, 2, Frame::NoFrame> PolarSector::jacobian(
    const std::array<T, 2>& source_coords) const {
  const double drho_dxi = 0.5 * (outer_radius_ - inner_radius_);
  const T rho = inner_radius_ + (source_coords[0] + 1.0) * drho_dxi;
  const auto [cos_phi, sin_phi, dphi_deta] =
      angle(source_coords[1], phi0_, phi1_, angular_distribution_);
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
  const T rho = inner_radius_ + (source_coords[0] + 1.0) * drho_dxi;
  const auto [cos_phi, sin_phi, dphi_deta] =
      angle(source_coords[1], phi0_, phi1_, angular_distribution_);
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
  size_t version = 1;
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
  // Version 1 added the angular distribution (version 0 was always Linear)
  if (version >= 1) {
    p | angular_distribution_;
  } else if (p.isUnpacking()) {
    angular_distribution_ = AngularDistribution::Linear;
  }
}

bool operator==(const PolarSector& lhs, const PolarSector& rhs) {
  return lhs.inner_radius_ == rhs.inner_radius_ and
         lhs.outer_radius_ == rhs.outer_radius_ and lhs.phi0_ == rhs.phi0_ and
         lhs.phi1_ == rhs.phi1_ and lhs.center_ == rhs.center_ and
         lhs.scale_ == rhs.scale_ and
         lhs.angular_distribution_ == rhs.angular_distribution_;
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

template <>
domain::CoordinateMaps::AngularDistribution
Options::create_from_yaml<domain::CoordinateMaps::AngularDistribution>::create<
    void>(const Options::Option& options) {
  const auto distribution = options.parse_as<std::string>();
  if (distribution == "Linear") {
    return domain::CoordinateMaps::AngularDistribution::Linear;
  } else if (distribution == "Cosine") {
    return domain::CoordinateMaps::AngularDistribution::Cosine;
  }
  PARSE_ERROR(options.context(),
              "AngularDistribution must be 'Linear' or 'Cosine'.");
}
