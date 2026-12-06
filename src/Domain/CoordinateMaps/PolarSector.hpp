// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <ostream>

#include "DataStructures/Tensor/TypeAliases.hpp"

/// \cond
namespace PUP {
class er;
}  // namespace PUP
namespace Options {
class Option;
template <typename T>
struct create_from_yaml;
}  // namespace Options
/// \endcond

namespace domain::CoordinateMaps {

/*!
 * \brief How the angular logical coordinate of a `PolarSector` is mapped to
 * the polar angle.
 *
 * - `Linear`: \f$\varphi\f$ is affine in \f$\eta\f$.
 * - `Cosine`: \f$\cos\varphi\f$ is affine in \f$\eta\f$. A function
 *   that is a polynomial in \f$\cos\varphi\f$ at fixed radius (e.g. the
 *   puncture and effective source of the self-force problem, see
 *   arXiv:2404.10083, Sec. IV) is then a polynomial in \f$\eta\f$. Requires
 *   \f$0 < \varphi_0 < \varphi_1 < \pi\f$, because the map degenerates
 *   where \f$\sin\varphi = 0\f$.
 */
enum class AngularDistribution { Linear, Cosine };

std::ostream& operator<<(std::ostream& os, AngularDistribution distribution);

/*!
 * \ingroup CoordinateMapsGroup
 *
 * \brief Map from the logical square to an (anisotropically scaled) annular
 * sector, possibly reaching down to the center.
 *
 * \details The map is linear in the radius and, for the default
 * `AngularDistribution::Linear`, in the angle,
 * \f{align*}
 *   \rho &= \rho_\mathrm{in} + \tfrac{1}{2}(1 + \xi)
 *     (\rho_\mathrm{out} - \rho_\mathrm{in}), &
 *   \varphi &= \varphi_0 + \tfrac{1}{2}(1 + \eta)(\varphi_1 - \varphi_0), \\
 *   x &= c_x + s_x \rho \cos\varphi, &
 *   y &= c_y + s_y \rho \sin\varphi,
 * \f}
 * i.e. polar coordinates around the center \f$(c_x, c_y)\f$ followed by the
 * scaling \f$(s_x, s_y)\f$, so that the "comoving" coordinates
 * \f$X = (x - c_x)/s_x\f$, \f$Y = (y - c_y)/s_y\f$ are polar in
 * \f$(\rho, \varphi)\f$.
 *
 * With \f$\rho_\mathrm{in} = 0\f$ the lower \f$\xi\f$ face collapses to the
 * center. There the Jacobian is singular and the \f$\eta\f$ row of the inverse
 * Jacobian diverges like \f$1/\rho\f$, but the \f$\xi\f$ row (which defines
 * the normal of the lower \f$\xi\f$ face) stays finite. This is why the scaling
 * is part of this map: composing a separate affine map would multiply the
 * diverging entries by zeros and produce NaNs.
 *
 * At \f$\rho = 0\f$ exactly the \f$\eta\f$ row is undefined (the angle is
 * not a coordinate there) and is **set to zero**, because SpECTRE traps
 * floating-point division by zero in tests and executables. These values are
 * not the limit of the true inverse Jacobian, so nothing should rely on
 * tangential derivatives on the collapsed face. That face has zero length
 * (\f$\det J = 0\f$), so its surface integrals vanish, and Gauss quadrature
 * places no volume grid points on it.
 *
 * With `AngularDistribution::Cosine` the angle is instead given by
 * \f$\cos\varphi = c_0 + \tfrac{1}{2}(1 + \eta)(c_1 - c_0)\f$ with
 * \f$c_i = \cos\varphi_i\f$, and \f$\sin\varphi = \sqrt{1 -
 * \cos^2\varphi}\f$ (so the sector must lie in \f$(0, \pi)\f$). The radial
 * direction and the treatment of the collapsed face are unchanged.
 *
 * The inverse of the center is \f$(\xi, \eta) = (-1, 0)\f$ (for
 * \f$\rho_\mathrm{in} = 0\f$), so a point lookup at the center finds every
 * sector that touches it.
 */
class PolarSector {
 public:
  static constexpr size_t dim = 2;

  PolarSector(double inner_radius, double outer_radius, double phi0,
              double phi1, const std::array<double, 2>& center,
              const std::array<double, 2>& scale,
              AngularDistribution angular_distribution =
                  AngularDistribution::Linear);

  PolarSector() = default;
  ~PolarSector() = default;
  PolarSector(PolarSector&&) = default;
  PolarSector(const PolarSector&) = default;
  PolarSector& operator=(const PolarSector&) = default;
  PolarSector& operator=(PolarSector&&) = default;

  template <typename T>
  std::array<T, 2> operator()(const std::array<T, 2>& source_coords) const;

  std::optional<std::array<double, 2>> inverse(
      const std::array<double, 2>& target_coords) const;

  template <typename T>
  tnsr::Ij<T, 2, Frame::NoFrame> jacobian(
      const std::array<T, 2>& source_coords) const;

  template <typename T>
  tnsr::Ij<T, 2, Frame::NoFrame> inv_jacobian(
      const std::array<T, 2>& source_coords) const;

  // NOLINTNEXTLINE(google-runtime-references)
  void pup(PUP::er& p);

  static constexpr bool is_identity() { return false; }

  static constexpr bool supports_hessian{false};

 private:
  friend bool operator==(const PolarSector& lhs, const PolarSector& rhs);

  double inner_radius_{};
  double outer_radius_{};
  double phi0_{};
  double phi1_{};
  std::array<double, 2> center_{};
  std::array<double, 2> scale_{};
  AngularDistribution angular_distribution_{AngularDistribution::Linear};
};

bool operator!=(const PolarSector& lhs, const PolarSector& rhs);

}  // namespace domain::CoordinateMaps

template <>
struct Options::create_from_yaml<domain::CoordinateMaps::AngularDistribution> {
  template <typename Metavariables>
  static domain::CoordinateMaps::AngularDistribution create(
      const Options::Option& options) {
    return create<void>(options);
  }
};
template <>
domain::CoordinateMaps::AngularDistribution
Options::create_from_yaml<domain::CoordinateMaps::AngularDistribution>::create<
    void>(const Options::Option& options);
