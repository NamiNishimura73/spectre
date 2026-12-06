// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/CoordinateMaps/CoonsPatch.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <optional>
#include <pup.h>
#include <pup_stl.h>
#include <utility>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Utilities/ConstantExpressions.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/GenerateInstantiations.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/MakeWithValue.hpp"

namespace domain::CoordinateMaps {

// ---------------------------------------------------------------------------
// Edge
// ---------------------------------------------------------------------------

CoonsPatch::Edge CoonsPatch::Edge::segment(const std::array<double, 2>& a,
                                           const std::array<double, 2>& b) {
  Edge edge{};
  edge.type_ = Type::Segment;
  edge.a_ = a;
  edge.b_ = b;
  return edge;
}

CoonsPatch::Edge CoonsPatch::Edge::projected_arc(
    const std::array<double, 2>& center, const double radius,
    const std::array<double, 2>& a, const std::array<double, 2>& b) {
  if (radius <= 0.0) {
    ERROR("The radius of a projected arc must be positive, but is " << radius);
  }
  // The segment from a to b must not pass through the center, otherwise the
  // projection is undefined. The closest point of the segment to the center
  // is at s = -a.(b-a)/|b-a|^2, clamped to [0, 1].
  const double d0 = b[0] - a[0];
  const double d1 = b[1] - a[1];
  const double dd = d0 * d0 + d1 * d1;
  const double s_min =
      dd > 0.0 ? std::clamp(-(a[0] * d0 + a[1] * d1) / dd, 0.0, 1.0) : 0.0;
  const double q_min = std::hypot(a[0] + s_min * d0, a[1] + s_min * d1);
  if (q_min <= 1.e-14 * std::max(std::hypot(a[0], a[1]), 1.0)) {
    ERROR("The segment of a projected arc must not pass through its center.");
  }
  Edge edge{};
  edge.type_ = Type::ProjectedArc;
  edge.center_ = center;
  edge.radius_ = radius;
  edge.a_ = a;
  edge.b_ = b;
  return edge;
}

CoonsPatch::Edge CoonsPatch::Edge::tanh_curve(const double x0, const double y0,
                                              const double y1,
                                              const double amplitude,
                                              const double length_scale) {
  if (length_scale <= 0.0) {
    ERROR("The length scale of a tanh curve must be positive, but is "
          << length_scale);
  }
  if (y1 == y0) {
    ERROR("A tanh curve must have y1 != y0.");
  }
  Edge edge{};
  edge.type_ = Type::TanhCurve;
  edge.x0_ = x0;
  edge.y0_ = y0;
  edge.y1_ = y1;
  edge.amplitude_ = amplitude;
  edge.length_scale_ = length_scale;
  return edge;
}

CoonsPatch::Edge CoonsPatch::Edge::circular_arc(
    const std::array<double, 2>& center, const double radius,
    const double phi0, const double phi1) {
  if (radius <= 0.0) {
    ERROR("The radius of a circular arc must be positive, but is " << radius);
  }
  if (phi1 == phi0) {
    ERROR("A circular arc must have phi1 != phi0.");
  }
  Edge edge{};
  edge.type_ = Type::CircularArc;
  edge.center_ = center;
  edge.radius_ = radius;
  edge.phi0_ = phi0;
  edge.phi1_ = phi1;
  return edge;
}

CoonsPatch::Edge CoonsPatch::Edge::cosine_arc(
    const std::array<double, 2>& center, const double radius,
    const double phi0, const double phi1) {
  if (phi0 <= 0.0 or phi0 >= M_PI or phi1 <= 0.0 or phi1 >= M_PI) {
    ERROR("A cosine arc needs 0 < phi0, phi1 < pi (sin(phi) must not "
          "vanish), but phi0 = "
          << phi0 << " and phi1 = " << phi1);
  }
  Edge edge = circular_arc(center, radius, phi0, phi1);
  edge.type_ = Type::CosineArc;
  return edge;
}

template <typename T>
std::array<T, 2> CoonsPatch::Edge::operator()(const T& s) const {
  switch (type_) {
    case Type::Segment:
      return {{a_[0] + s * (b_[0] - a_[0]), a_[1] + s * (b_[1] - a_[1])}};
    case Type::ProjectedArc: {
      const T q0 = a_[0] + s * (b_[0] - a_[0]);
      const T q1 = a_[1] + s * (b_[1] - a_[1]);
      const T radius_over_q = radius_ / sqrt(square(q0) + square(q1));
      return {{center_[0] + radius_over_q * q0,
               center_[1] + radius_over_q * q1}};
    }
    case Type::TanhCurve: {
      const T y = y0_ + s * (y1_ - y0_);
      return {{x0_ + amplitude_ * tanh((y - y0_) / length_scale_), y}};
    }
    case Type::CircularArc: {
      const T phi = phi0_ + s * (phi1_ - phi0_);
      return {{center_[0] + radius_ * cos(phi),
               center_[1] + radius_ * sin(phi)}};
    }
    case Type::CosineArc: {
      // Same expression as PolarSector with AngularDistribution::Cosine, so
      // the two faces agree to roundoff
      const double c0 = cos(phi0_);
      const T cos_phi = c0 + s * (cos(phi1_) - c0);
      return {{center_[0] + radius_ * cos_phi,
               center_[1] + radius_ * sqrt(1.0 - square(cos_phi))}};
    }
    default:
      ERROR("Unknown CoonsPatch::Edge type");
  }
}

template <typename T>
std::array<T, 2> CoonsPatch::Edge::deriv(const T& s) const {
  switch (type_) {
    case Type::Segment:
      return {{make_with_value<T>(s, b_[0] - a_[0]),
               make_with_value<T>(s, b_[1] - a_[1])}};
    case Type::ProjectedArc: {
      // P = c + R q / |q|  =>  dP/ds = R (d - q (q.d) / |q|^2) / |q|
      const double d0 = b_[0] - a_[0];
      const double d1 = b_[1] - a_[1];
      const T q0 = a_[0] + s * d0;
      const T q1 = a_[1] + s * d1;
      const T q_squared = square(q0) + square(q1);
      const T q_dot_d_over_q_squared = (q0 * d0 + q1 * d1) / q_squared;
      const T radius_over_q = radius_ / sqrt(q_squared);
      return {{radius_over_q * (d0 - q0 * q_dot_d_over_q_squared),
               radius_over_q * (d1 - q1 * q_dot_d_over_q_squared)}};
    }
    case Type::TanhCurve: {
      const double dy_ds = y1_ - y0_;
      const T y = y0_ + s * dy_ds;
      const T tanh_arg = tanh((y - y0_) / length_scale_);
      return {{amplitude_ * (1.0 - square(tanh_arg)) * dy_ds / length_scale_,
               make_with_value<T>(s, dy_ds)}};
    }
    case Type::CircularArc: {
      const double dphi_ds = phi1_ - phi0_;
      const T phi = phi0_ + s * dphi_ds;
      return {{-radius_ * dphi_ds * sin(phi), radius_ * dphi_ds * cos(phi)}};
    }
    case Type::CosineArc: {
      // P = c + R (cos, sqrt(1 - cos^2))  =>  dP/ds = R dc/ds (1, -cos / sin)
      const double c0 = cos(phi0_);
      const double dc_ds = cos(phi1_) - c0;
      const T cos_phi = c0 + s * dc_ds;
      return {{make_with_value<T>(s, radius_ * dc_ds),
               -radius_ * dc_ds * cos_phi / sqrt(1.0 - square(cos_phi))}};
    }
    default:
      ERROR("Unknown CoonsPatch::Edge type");
  }
}

void CoonsPatch::Edge::pup(PUP::er& p) {
  size_t version = 0;
  p | version;
  // Remember to increment the version number when making changes to this
  // function. Retain support for unpacking data written by previous versions
  // whenever possible. See `Domain` docs for details.
  p | type_;
  p | a_;
  p | b_;
  p | center_;
  p | radius_;
  p | x0_;
  p | y0_;
  p | y1_;
  p | amplitude_;
  p | length_scale_;
  p | phi0_;
  p | phi1_;
}

bool operator==(const CoonsPatch::Edge& lhs, const CoonsPatch::Edge& rhs) {
  return lhs.type_ == rhs.type_ and lhs.a_ == rhs.a_ and lhs.b_ == rhs.b_ and
         lhs.center_ == rhs.center_ and lhs.radius_ == rhs.radius_ and
         lhs.x0_ == rhs.x0_ and lhs.y0_ == rhs.y0_ and lhs.y1_ == rhs.y1_ and
         lhs.amplitude_ == rhs.amplitude_ and
         lhs.length_scale_ == rhs.length_scale_ and lhs.phi0_ == rhs.phi0_ and
         lhs.phi1_ == rhs.phi1_;
}

bool operator!=(const CoonsPatch::Edge& lhs, const CoonsPatch::Edge& rhs) {
  return not(lhs == rhs);
}

// ---------------------------------------------------------------------------
// CoonsPatch
// ---------------------------------------------------------------------------

CoonsPatch::CoonsPatch(Edge bottom, Edge top, Edge left, Edge right)
    : bottom_(std::move(bottom)),
      top_(std::move(top)),
      left_(std::move(left)),
      right_(std::move(right)) {
  p00_ = bottom_(0.0);
  p10_ = bottom_(1.0);
  p01_ = top_(0.0);
  p11_ = top_(1.0);
  length_scale_ = std::max({std::hypot(p11_[0] - p00_[0], p11_[1] - p00_[1]),
                            std::hypot(p10_[0] - p01_[0], p10_[1] - p01_[1])});
  if (length_scale_ <= 0.0) {
    ERROR("The Coons patch is degenerate: all corners coincide.");
  }
  // The edges must meet at the corners
  const auto check_corner = [this](const std::array<double, 2>& p,
                                   const std::array<double, 2>& q,
                                   const char* const name) {
    if (std::hypot(p[0] - q[0], p[1] - q[1]) > 1.e-12 * length_scale_) {
      ERROR("The edges of the Coons patch do not meet at the "
            << name << " corner: (" << p[0] << ", " << p[1] << ") vs ("
            << q[0] << ", " << q[1] << ").");
    }
  };
  check_corner(p00_, left_(0.0), "lower-left (bottom(0) vs left(0))");
  check_corner(p10_, right_(0.0), "lower-right (bottom(1) vs right(0))");
  check_corner(p01_, left_(1.0), "upper-left (top(0) vs left(1))");
  check_corner(p11_, right_(1.0), "upper-right (top(1) vs right(1))");
}

template <typename T>
std::array<T, 2> CoonsPatch::operator()(
    const std::array<T, 2>& source_coords) const {
  const T s = 0.5 * (source_coords[0] + 1.0);
  const T t = 0.5 * (source_coords[1] + 1.0);
  const auto b = bottom_(s);
  const auto tp = top_(s);
  const auto l = left_(t);
  const auto r = right_(t);
  std::array<T, 2> result{};
  for (size_t i = 0; i < 2; ++i) {
    gsl::at(result, i) =
        (1.0 - t) * gsl::at(b, i) + t * gsl::at(tp, i) +
        (1.0 - s) * gsl::at(l, i) + s * gsl::at(r, i) -
        ((1.0 - s) * (1.0 - t) * gsl::at(p00_, i) +
         s * (1.0 - t) * gsl::at(p10_, i) + (1.0 - s) * t * gsl::at(p01_, i) +
         s * t * gsl::at(p11_, i));
  }
  return result;
}

template <typename T>
tnsr::Ij<T, 2, Frame::NoFrame> CoonsPatch::jacobian(
    const std::array<T, 2>& source_coords) const {
  const T s = 0.5 * (source_coords[0] + 1.0);
  const T t = 0.5 * (source_coords[1] + 1.0);
  const auto b = bottom_(s);
  const auto tp = top_(s);
  const auto l = left_(t);
  const auto r = right_(t);
  const auto db = bottom_.deriv(s);
  const auto dtp = top_.deriv(s);
  const auto dl = left_.deriv(t);
  const auto dr = right_.deriv(t);
  tnsr::Ij<T, 2, Frame::NoFrame> jac{make_with_value<T>(source_coords[0], 0.)};
  for (size_t i = 0; i < 2; ++i) {
    // dx/dxi = 0.5 dx/ds
    jac.get(i, 0) =
        0.5 * ((1.0 - t) * gsl::at(db, i) + t * gsl::at(dtp, i) -
               gsl::at(l, i) + gsl::at(r, i) -
               ((1.0 - t) * (gsl::at(p10_, i) - gsl::at(p00_, i)) +
                t * (gsl::at(p11_, i) - gsl::at(p01_, i))));
    // dx/deta = 0.5 dx/dt
    jac.get(i, 1) =
        0.5 * (gsl::at(tp, i) - gsl::at(b, i) + (1.0 - s) * gsl::at(dl, i) +
               s * gsl::at(dr, i) -
               ((1.0 - s) * (gsl::at(p01_, i) - gsl::at(p00_, i)) +
                s * (gsl::at(p11_, i) - gsl::at(p10_, i))));
  }
  return jac;
}

template <typename T>
tnsr::Ij<T, 2, Frame::NoFrame> CoonsPatch::inv_jacobian(
    const std::array<T, 2>& source_coords) const {
  const auto jac = jacobian(source_coords);
  const T one_over_det =
      1.0 / (get<0, 0>(jac) * get<1, 1>(jac) - get<0, 1>(jac) * get<1, 0>(jac));
  tnsr::Ij<T, 2, Frame::NoFrame> inv_jac{
      make_with_value<T>(source_coords[0], 0.)};
  get<0, 0>(inv_jac) = get<1, 1>(jac) * one_over_det;
  get<0, 1>(inv_jac) = -get<0, 1>(jac) * one_over_det;
  get<1, 0>(inv_jac) = -get<1, 0>(jac) * one_over_det;
  get<1, 1>(inv_jac) = get<0, 0>(jac) * one_over_det;
  return inv_jac;
}

std::optional<std::array<double, 2>> CoonsPatch::inverse(
    const std::array<double, 2>& target_coords) const {
  // Newton-Raphson from a few starting points. The map is smooth and close to
  // bilinear for reasonable patches, so the center usually suffices; the other
  // starting points help near strongly curved edges.
  constexpr size_t max_iterations = 50;
  const double tolerance = 1.e-14 * length_scale_;
  // Logical coordinates outside this range are treated as "not in the map's
  // range", where the Newton iteration may not be reliable.
  constexpr double max_logical = 2.0;
  for (const auto& guess :
       std::array<std::array<double, 2>, 5>{{{{0.0, 0.0}},
                                             {{-0.5, -0.5}},
                                             {{0.5, -0.5}},
                                             {{-0.5, 0.5}},
                                             {{0.5, 0.5}}}}) {
    std::array<double, 2> logical = guess;
    for (size_t iteration = 0; iteration < max_iterations; ++iteration) {
      const auto x = (*this)(logical);
      const double f0 = x[0] - target_coords[0];
      const double f1 = x[1] - target_coords[1];
      if (std::hypot(f0, f1) <= tolerance) {
        return logical;
      }
      const auto jac = jacobian(logical);
      const double det = get<0, 0>(jac) * get<1, 1>(jac) -
                         get<0, 1>(jac) * get<1, 0>(jac);
      if (det == 0.0) {
        break;
      }
      std::array<double, 2> step{
          {(get<1, 1>(jac) * f0 - get<0, 1>(jac) * f1) / det,
           (-get<1, 0>(jac) * f0 + get<0, 0>(jac) * f1) / det}};
      // Limit the step size to keep the iteration in a sensible region
      const double step_size = std::hypot(step[0], step[1]);
      if (step_size > 0.5) {
        step[0] *= 0.5 / step_size;
        step[1] *= 0.5 / step_size;
      }
      logical[0] -= step[0];
      logical[1] -= step[1];
      if (std::abs(logical[0]) > max_logical or
          std::abs(logical[1]) > max_logical) {
        break;
      }
    }
  }
  return std::nullopt;
}

void CoonsPatch::pup(PUP::er& p) {
  size_t version = 0;
  p | version;
  // Remember to increment the version number when making changes to this
  // function. Retain support for unpacking data written by previous versions
  // whenever possible. See `Domain` docs for details.
  p | bottom_;
  p | top_;
  p | left_;
  p | right_;
  p | p00_;
  p | p10_;
  p | p01_;
  p | p11_;
  p | length_scale_;
}

bool operator==(const CoonsPatch& lhs, const CoonsPatch& rhs) {
  return lhs.bottom_ == rhs.bottom_ and lhs.top_ == rhs.top_ and
         lhs.left_ == rhs.left_ and lhs.right_ == rhs.right_;
}

bool operator!=(const CoonsPatch& lhs, const CoonsPatch& rhs) {
  return not(lhs == rhs);
}

#define DTYPE(data) BOOST_PP_TUPLE_ELEM(0, data)

#define INSTANTIATE(_, data)                                               \
  template std::array<DTYPE(data), 2> CoonsPatch::Edge::operator()(        \
      const DTYPE(data) & s) const;                                        \
  template std::array<DTYPE(data), 2> CoonsPatch::Edge::deriv(             \
      const DTYPE(data) & s) const;                                        \
  template std::array<DTYPE(data), 2> CoonsPatch::operator()(              \
      const std::array<DTYPE(data), 2>& source_coords) const;              \
  template tnsr::Ij<DTYPE(data), 2, Frame::NoFrame> CoonsPatch::jacobian(  \
      const std::array<DTYPE(data), 2>& source_coords) const;              \
  template tnsr::Ij<DTYPE(data), 2, Frame::NoFrame>                        \
  CoonsPatch::inv_jacobian(const std::array<DTYPE(data), 2>& source_coords) \
      const;

GENERATE_INSTANTIATIONS(INSTANTIATE, (double, DataVector))

#undef INSTANTIATE
#undef DTYPE
}  // namespace domain::CoordinateMaps
