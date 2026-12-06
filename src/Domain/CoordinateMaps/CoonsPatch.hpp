// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <optional>

#include "DataStructures/Tensor/TypeAliases.hpp"

/// \cond
namespace PUP {
class er;
}  // namespace PUP
/// \endcond

namespace domain::CoordinateMaps {

/*!
 * \ingroup CoordinateMapsGroup
 *
 * \brief Transfinite (Coons patch) map from the logical square to a 2D
 * region bounded by four curved edges.
 *
 * \details The region is defined by its four edges, each given as a curve
 * \f$\vec{P}(s)\f$ with \f$s \in [0, 1]\f$:
 *
 * - `bottom` \f$\vec{B}(s)\f$ (the \f$\eta = -1\f$ face) and `top`
 *   \f$\vec{T}(s)\f$ (the \f$\eta = +1\f$ face) run with \f$\xi\f$, i.e.
 *   \f$s = (1 + \xi) / 2\f$,
 * - `left` \f$\vec{L}(t)\f$ (the \f$\xi = -1\f$ face) and `right`
 *   \f$\vec{R}(t)\f$ (the \f$\xi = +1\f$ face) run with \f$\eta\f$, i.e.
 *   \f$t = (1 + \eta) / 2\f$.
 *
 * The edges must meet at the four corners: \f$\vec{B}(0) = \vec{L}(0)\f$,
 * \f$\vec{B}(1) = \vec{R}(0)\f$, \f$\vec{T}(0) = \vec{L}(1)\f$ and
 * \f$\vec{T}(1) = \vec{R}(1)\f$. The map is the bilinearly blended Coons patch
 *
 * \f{align*}
 *   \vec{x}(\xi, \eta) =\ & (1 - t)\,\vec{B}(s) + t\,\vec{T}(s)
 *     + (1 - s)\,\vec{L}(t) + s\,\vec{R}(t) \\
 *   & - \big[(1 - s)(1 - t)\,\vec{P}_{00} + s(1 - t)\,\vec{P}_{10}
 *     + (1 - s)\,t\,\vec{P}_{01} + s\,t\,\vec{P}_{11}\big],
 * \f}
 *
 * where \f$\vec{P}_{00} = \vec{B}(0)\f$, \f$\vec{P}_{10} = \vec{B}(1)\f$,
 * \f$\vec{P}_{01} = \vec{T}(0)\f$ and \f$\vec{P}_{11} = \vec{T}(1)\f$. The map
 * reproduces each edge exactly on the corresponding logical face, so two
 * blocks that share an edge curve (with the same parameterization, possibly
 * reversed) are conforming.
 *
 * The available edge types are listed in `CoonsPatch::Edge`. In particular,
 * `Edge::projected_arc` reproduces the outer face of a non-equiangular
 * `Wedge<2>` with outer sphericity 1, so a Coons patch can be attached to the
 * outside of such a wedge.
 *
 * The inverse is computed with a Newton-Raphson iteration. The Jacobian is
 * singular where two edges meet at a corner with zero angle (tangent edges);
 * such corners should be avoided.
 */
class CoonsPatch {
 public:
  static constexpr size_t dim = 2;

  /*!
   * \brief An edge curve \f$\vec{P}(s)\f$, \f$s \in [0, 1]\f$.
   *
   * Construct with one of the static functions:
   * - `segment(a, b)`: the straight segment
   *   \f$\vec{P}(s) = \vec{a} + s(\vec{b} - \vec{a})\f$.
   * - `projected_arc(center, radius, a, b)`: the segment from \f$\vec{a}\f$ to
   *   \f$\vec{b}\f$ projected radially onto the circle of radius \f$R\f$
   *   around `center`, \f$\vec{P}(s) = \vec{c} + R\,\vec{q}/|\vec{q}|\f$ with
   *   \f$\vec{q} = \vec{a} + s(\vec{b} - \vec{a})\f$. The points \f$\vec{a}\f$
   *   and \f$\vec{b}\f$ are relative to `center`, and their scale does not
   *   matter. For \f$\vec{a}\f$, \f$\vec{b}\f$ on a side of the unit square
   *   this is the outer face of a non-equiangular `Wedge<2>` with outer
   *   sphericity 1, e.g. `a = {-1, 0}`, `b = {-1, 1}` for the upper half of
   *   the \f$-x\f$ wedge.
   * - `circular_arc(center, radius, phi0, phi1)`: the arc of radius \f$R\f$
   *   around `center` with the angle linear in \f$s\f$,
   *   \f$\vec{P}(s) = \vec{c} + R(\cos\varphi, \sin\varphi)\f$ with
   *   \f$\varphi = \varphi_0 + s(\varphi_1 - \varphi_0)\f$. This is the
   *   outer face of a `PolarSector`, so a Coons patch can be attached to it.
   * - `cosine_arc(center, radius, phi0, phi1)`: the same arc, but with
   *   \f$\cos\varphi\f$ linear in \f$s\f$,
   *   \f$\cos\varphi = \cos\varphi_0 + s(\cos\varphi_1 - \cos\varphi_0)\f$
   *   and \f$\sin\varphi = \sqrt{1 - \cos^2\varphi}\f$. This is the outer
   *   face of a `PolarSector` with `AngularDistribution::Cosine`. Requires
   *   \f$0 < \varphi_0, \varphi_1 < \pi\f$.
   * - `tanh_curve(x0, y0, y1, amplitude, length_scale)`: a curve that runs
   *   from \f$y_0\f$ to \f$y_1\f$ with
   *   \f$y(s) = y_0 + s(y_1 - y_0)\f$ and
   *   \f$x(s) = x_0 + A \tanh\big((y(s) - y_0) / \ell\big)\f$. It starts at
   *   \f$(x_0, y_0)\f$ with slope \f$dx/dy = A/\ell\f$ and becomes parallel to
   *   the \f$y\f$-axis for \f$y - y_0 \gg \ell\f$.
   */
  class Edge {
   public:
    enum class Type {
      Segment,
      ProjectedArc,
      TanhCurve,
      CircularArc,
      CosineArc
    };

    Edge() = default;

    static Edge segment(const std::array<double, 2>& a,
                        const std::array<double, 2>& b);
    static Edge projected_arc(const std::array<double, 2>& center,
                              double radius, const std::array<double, 2>& a,
                              const std::array<double, 2>& b);
    static Edge tanh_curve(double x0, double y0, double y1, double amplitude,
                           double length_scale);
    static Edge circular_arc(const std::array<double, 2>& center, double radius,
                             double phi0, double phi1);
    static Edge cosine_arc(const std::array<double, 2>& center, double radius,
                           double phi0, double phi1);

    /// The point \f$\vec{P}(s)\f$
    template <typename T>
    std::array<T, 2> operator()(const T& s) const;

    /// The derivative \f$d\vec{P}/ds\f$
    template <typename T>
    std::array<T, 2> deriv(const T& s) const;

    Type type() const { return type_; }

    // NOLINTNEXTLINE(google-runtime-references)
    void pup(PUP::er& p);

    friend bool operator==(const Edge& lhs, const Edge& rhs);

   private:
    Type type_{Type::Segment};
    // Segment and ProjectedArc: endpoints a and b
    std::array<double, 2> a_{};
    std::array<double, 2> b_{};
    // ProjectedArc, CircularArc and CosineArc: center and radius
    std::array<double, 2> center_{};
    double radius_{};
    // CircularArc and CosineArc: start and end angles
    double phi0_{};
    double phi1_{};
    // TanhCurve
    double x0_{};
    double y0_{};
    double y1_{};
    double amplitude_{};
    double length_scale_{};
  };

  CoonsPatch(Edge bottom, Edge top, Edge left, Edge right);

  CoonsPatch() = default;
  ~CoonsPatch() = default;
  CoonsPatch(CoonsPatch&&) = default;
  CoonsPatch(const CoonsPatch&) = default;
  CoonsPatch& operator=(const CoonsPatch&) = default;
  CoonsPatch& operator=(CoonsPatch&&) = default;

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

  const Edge& bottom() const { return bottom_; }
  const Edge& top() const { return top_; }
  const Edge& left() const { return left_; }
  const Edge& right() const { return right_; }

 private:
  friend bool operator==(const CoonsPatch& lhs, const CoonsPatch& rhs);

  Edge bottom_{};
  Edge top_{};
  Edge left_{};
  Edge right_{};
  // Corners P00 = B(0), P10 = B(1), P01 = T(0), P11 = T(1)
  std::array<double, 2> p00_{};
  std::array<double, 2> p10_{};
  std::array<double, 2> p01_{};
  std::array<double, 2> p11_{};
  // Size of the patch, used for tolerances in the inverse
  double length_scale_{};
};

bool operator!=(const CoonsPatch::Edge& lhs, const CoonsPatch::Edge& rhs);
bool operator!=(const CoonsPatch& lhs, const CoonsPatch& rhs);

}  // namespace domain::CoordinateMaps
