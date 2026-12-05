// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/Creators/HalfDiskBlend.hpp"

#include <array>
#include <cmath>
#include <exception>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "Domain/Block.hpp"
#include "Domain/BoundaryConditions/Periodic.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoonsPatch.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/Wedge.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/ExpandOverBlocks.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Options/ParseError.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"

namespace Frame {
struct Inertial;
struct BlockLogical;
}  // namespace Frame

namespace domain::creators {
HalfDiskBlend::HalfDiskBlend(
    typename InnerRadius::type inner_radius,
    typename OuterRadius::type outer_radius,
    typename PolarOuterRadius::type polar_outer_radius,
    typename Center::type center, typename Scale::type scale,
    typename PolarRadialDistribution::type polar_radial_distribution,
    typename InnerStripBounds::type inner_strip_bounds,
    typename OuterStripBounds::type outer_strip_bounds,
    typename UpperBound::type upper_bound,
    typename StripTilt::type strip_tilt,
    const typename InitialRefinement::type& initial_refinement,
    const typename InitialGridPoints::type& initial_number_of_grid_points,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
        equator_boundary_condition,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
        outer_boundary_condition,
    const Options::Context& context)
    : inner_radius_(inner_radius),
      outer_radius_(outer_radius),
      polar_outer_radius_(polar_outer_radius),
      center_(center),
      scale_(scale),
      polar_radial_distribution_(polar_radial_distribution),
      inner_strip_bounds_(inner_strip_bounds),
      outer_strip_bounds_(outer_strip_bounds),
      upper_bound_(upper_bound),
      strip_tilt_(strip_tilt),
      equator_boundary_condition_(std::move(equator_boundary_condition)),
      outer_boundary_condition_(std::move(outer_boundary_condition)) {
  if (inner_radius_ <= 0.) {
    PARSE_ERROR(context, "InnerRadius must be positive.");
  }
  if (outer_radius_ <= inner_radius_) {
    PARSE_ERROR(context, "OuterRadius must be larger than InnerRadius.");
  }
  if (polar_outer_radius_ <= outer_radius_) {
    PARSE_ERROR(context, "PolarOuterRadius must be larger than OuterRadius.");
  }
  if (polar_radial_distribution_ != CoordinateMaps::Distribution::Linear and
      polar_radial_distribution_ !=
          CoordinateMaps::Distribution::Logarithmic and
      polar_radial_distribution_ != CoordinateMaps::Distribution::Inverse) {
    PARSE_ERROR(context,
                "PolarRadialDistribution must be Linear, Logarithmic or "
                "Inverse, not "
                    << polar_radial_distribution_ << ".");
  }
  if (scale_[0] <= 0. or scale_[1] <= 0.) {
    PARSE_ERROR(context, "Scale factors must be positive.");
  }
  if (strip_tilt_[0] <= 0. or strip_tilt_[1] <= 0.) {
    PARSE_ERROR(context,
                "StripTilt [w, y_c] must both be positive. (w = 0 makes the "
                "column face tangent to the PolarOuterRadius circle.)");
  }
  // The top must lie above the 45-degree points of the outer circle, where the
  // middle column's vertical sides start.
  const double y_45 = scale_[1] * polar_outer_radius_ / sqrt(2.);
  if (upper_bound_ <= y_45) {
    PARSE_ERROR(context,
                "UpperBound must be above the 45-degree points of the "
                "PolarOuterRadius circle, y = s_y R2 / sqrt(2) = "
                    << y_45 << ".");
  }
  // The strips must line up with the tilted faces: their outermost points
  // (at the top) are x_-+ -+ w tanh(y_max / y_c).
  const double tilt_at_top =
      strip_tilt_[0] * std::tanh(upper_bound_ / strip_tilt_[1]);
  const double x_minus_top =
      center_ - scale_[0] * polar_outer_radius_ - tilt_at_top;
  const double x_plus_top =
      center_ + scale_[0] * polar_outer_radius_ + tilt_at_top;
  if (not(inner_strip_bounds_[0] < inner_strip_bounds_[1] and
          inner_strip_bounds_[1] < x_minus_top)) {
    PARSE_ERROR(context,
                "InnerStripBounds must be increasing and lie left of the "
                "tilted face, whose leftmost point is x_- - w tanh(y_max / "
                "y_c) = "
                    << x_minus_top << ".");
  }
  if (not(x_plus_top < outer_strip_bounds_[0] and
          outer_strip_bounds_[0] < outer_strip_bounds_[1])) {
    PARSE_ERROR(context,
                "OuterStripBounds must be increasing and lie right of the "
                "tilted face, whose rightmost point is x_+ + w tanh(y_max / "
                "y_c) = "
                    << x_plus_top << ".");
  }
  if ((equator_boundary_condition_ == nullptr) !=
      (outer_boundary_condition_ == nullptr)) {
    PARSE_ERROR(context,
                "Specify either both or neither of the boundary conditions.");
  }
  using domain::BoundaryConditions::is_periodic;
  if ((equator_boundary_condition_ != nullptr and
       is_periodic(equator_boundary_condition_)) or
      (outer_boundary_condition_ != nullptr and
       is_periodic(outer_boundary_condition_))) {
    PARSE_ERROR(context,
                "Cannot have periodic boundary conditions on a half-disk.");
  }

  block_names_ = {"Core",        "WedgeUpperX", "WedgeUpperY", "WedgeLowerX",
                  "PolarUpperX", "PolarUpperY", "PolarLowerX", "D1Left",
                  "D1Middle",    "D1Right",     "D3v",         "D3t",
                  "D0t",         "D0u"};
  // No groups named like a block (ExpandOverBlocks would report a duplicate):
  // Core and the strips are addressed by their block names.
  for (size_t i = 1; i < 4; ++i) {
    block_groups_["Wedges"].insert(block_names_[i]);
  }
  for (size_t i = 4; i < 7; ++i) {
    block_groups_["PolarLayer"].insert(block_names_[i]);
  }
  for (size_t i = 7; i < 10; ++i) {
    block_groups_["D1"].insert(block_names_[i]);
  }

  // Expand initial refinement and number of grid points over all blocks.
  // Must come after block_names_ and block_groups_ are set.
  const ExpandOverBlocks<std::array<size_t, 2>> expand_over_blocks{
      block_names_, block_groups_};
  try {
    initial_refinement_ = std::visit(expand_over_blocks, initial_refinement);
  } catch (const std::exception& error) {
    PARSE_ERROR(context, "Invalid 'InitialRefinement': " << error.what());
  }
  try {
    initial_number_of_grid_points_ =
        std::visit(expand_over_blocks, initial_number_of_grid_points);
  } catch (const std::exception& error) {
    PARSE_ERROR(context, "Invalid 'InitialGridPoints': " << error.what());
  }
}

Domain<2> HalfDiskBlend::create_domain() const {
  using Wedge2D = CoordinateMaps::Wedge<2>;
  using Halves = Wedge2D::WedgeHalves;
  using CoonsPatch = CoordinateMaps::CoonsPatch;
  using Edge = CoonsPatch::Edge;

  // Vertices (comoving coordinates unless noted):
  // 0-3 core corners (-a,0), (a,0), (-a,a), (a,a);
  // 4-7 on the R_out circle at 180, 0, 135, 45 degrees;
  // 8-11 on the R2 circle at 180, 0, 135, 45 degrees;
  // 12-13 top ends of the tilted faces, (X_tl, Y_max) and (X_tr, Y_max);
  // 14-15 top ends of the vertical column faces, (-R2/sqrt2, Y_max) and
  //   (R2/sqrt2, Y_max);
  // 16-23 strip corners (inertial): x_in, x_v, x_u, x_out, each at y = 0 and
  //   y = y_max (even: y = 0, odd: y = y_max).
  const std::vector<std::array<size_t, 4>> corners{
      {{0, 1, 2, 3}},      // Core
      {{1, 5, 3, 7}},      // +x half wedge (thin layer)
      {{3, 7, 2, 6}},      // +y wedge (thin layer)
      {{2, 6, 0, 4}},      // -x half wedge (thin layer)
      {{5, 9, 7, 11}},     // +x half wedge (polar layer)
      {{7, 11, 6, 10}},    // +y wedge (polar layer)
      {{6, 10, 4, 8}},     // -x half wedge (polar layer)
      {{8, 10, 12, 14}},   // D1Left
      {{10, 11, 14, 15}},  // D1Middle
      {{11, 9, 15, 13}},   // D1Right
      {{16, 18, 17, 19}},  // D3v
      {{18, 8, 19, 12}},   // D3t
      {{9, 20, 13, 21}},   // D0t
      {{20, 22, 21, 23}}   // D0u
  };

  // Comoving (X, Y) -> inertial (x, y) = (center + s_x X, s_y Y)
  const Affine2D to_inertial{Affine{-1., 1., center_ - scale_[0],
                                    center_ + scale_[0]},
                             Affine{-1., 1., -scale_[1], scale_[1]}};

  // Core: half-square X in [-a, a], Y in [0, a], composed directly with the
  // comoving -> inertial scaling
  const double a = inner_radius_ / sqrt(2.);
  const Affine2D core_map{
      Affine{-1., 1., center_ - scale_[0] * a, center_ + scale_[0] * a},
      Affine{-1., 1., 0., scale_[1] * a}};

  // Wedges as in HalfDisk: xi radial outward, eta counterclockwise,
  // non-equiangular everywhere.
  constexpr bool equiangular = false;
  const std::array<OrientationMap<2>, 3> orientations{
      {OrientationMap<2>{std::array<Direction<2>, 2>{
           {Direction<2>::upper_xi(), Direction<2>::upper_eta()}}},
       OrientationMap<2>{std::array<Direction<2>, 2>{
           {Direction<2>::lower_eta(), Direction<2>::upper_xi()}}},
       OrientationMap<2>{std::array<Direction<2>, 2>{
           {Direction<2>::lower_xi(), Direction<2>::lower_eta()}}}}};
  const std::array<Halves, 3> halves{
      {Halves::UpperOnly, Halves::Both, Halves::LowerOnly}};

  std::vector<std::unique_ptr<
      domain::CoordinateMapBase<Frame::BlockLogical, Frame::Inertial, 2>>>
      coord_maps{};
  coord_maps.reserve(number_of_blocks);
  coord_maps.emplace_back(
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          core_map));
  // Thin layer: flat inner face, circular outer face, always linear
  for (size_t i = 0; i < 3; ++i) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Wedge2D{inner_radius_, outer_radius_, 0., 1.,
                    gsl::at(orientations, i), equiangular, gsl::at(halves, i),
                    CoordinateMaps::Distribution::Linear},
            to_inertial));
  }
  // Polar layer: circular on both faces
  for (size_t i = 0; i < 3; ++i) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Wedge2D{outer_radius_, polar_outer_radius_, 1., 1.,
                    gsl::at(orientations, i), equiangular, gsl::at(halves, i),
                    polar_radial_distribution_},
            to_inertial));
  }

  // Edge curves of the blended blocks, in comoving coordinates. Every curve
  // that is shared by two blocks is constructed once and used by both, so the
  // common face has the same parameterization on both sides.
  const double r2 = polar_outer_radius_;
  const double x_45 = r2 / sqrt(2.);
  const double y_max = upper_bound_ / scale_[1];
  // Tilted faces x(y) = x_-+ -+ w tanh(y / y_c) in comoving coordinates:
  // amplitude w / s_x, length scale y_c / s_y
  const double tilt_amplitude = strip_tilt_[0] / scale_[0];
  const double tilt_length = strip_tilt_[1] / scale_[1];
  const Edge left_tilt =
      Edge::tanh_curve(-r2, 0., y_max, -tilt_amplitude, tilt_length);
  const Edge right_tilt =
      Edge::tanh_curve(r2, 0., y_max, tilt_amplitude, tilt_length);
  const double x_top_left = left_tilt(1.)[0];
  const double x_top_right = right_tilt(1.)[0];
  // Vertical sides of the middle column, from the 135 / 45 degree points
  const Edge left_vertical = Edge::segment({{-x_45, x_45}}, {{-x_45, y_max}});
  const Edge right_vertical = Edge::segment({{x_45, x_45}}, {{x_45, y_max}});
  // Strip faces x = x_v, x_u
  const double x_v = (inner_strip_bounds_[1] - center_) / scale_[0];
  const double x_u = (outer_strip_bounds_[0] - center_) / scale_[0];

  // Bottom arcs: the polar layer's outer faces, i.e. the radial projections
  // of the sides of the unit square, running left to right (in xi)
  const std::array<double, 2> origin{{0., 0.}};
  const auto add_coons = [&coord_maps, &to_inertial](
                             const Edge& bottom, const Edge& top,
                             const Edge& left, const Edge& right) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            CoonsPatch{bottom, top, left, right}, to_inertial));
  };
  // D1Left: 180 -> 135 degrees
  add_coons(Edge::projected_arc(origin, r2, {{-1., 0.}}, {{-1., 1.}}),
            Edge::segment({{x_top_left, y_max}}, {{-x_45, y_max}}), left_tilt,
            left_vertical);
  // D1Middle: 135 -> 45 degrees
  add_coons(Edge::projected_arc(origin, r2, {{-1., 1.}}, {{1., 1.}}),
            Edge::segment({{-x_45, y_max}}, {{x_45, y_max}}), left_vertical,
            right_vertical);
  // D1Right: 45 -> 0 degrees
  add_coons(Edge::projected_arc(origin, r2, {{1., 1.}}, {{1., 0.}}),
            Edge::segment({{x_45, y_max}}, {{x_top_right, y_max}}),
            right_vertical, right_tilt);

  // Affine strips, directly in inertial coordinates (xi along x, eta along y)
  const auto add_rectangle = [&coord_maps, this](const double x_lo,
                                                 const double x_hi) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Affine2D{Affine{-1., 1., x_lo, x_hi},
                     Affine{-1., 1., 0., upper_bound_}}));
  };
  // D3v
  add_rectangle(inner_strip_bounds_[0], inner_strip_bounds_[1]);
  // D3t: from x = x_v to the left tilted face
  add_coons(Edge::segment({{x_v, 0.}}, {{-r2, 0.}}),
            Edge::segment({{x_v, y_max}}, {{x_top_left, y_max}}),
            Edge::segment({{x_v, 0.}}, {{x_v, y_max}}), left_tilt);
  // D0t: from the right tilted face to x = x_u
  add_coons(Edge::segment({{r2, 0.}}, {{x_u, 0.}}),
            Edge::segment({{x_top_right, y_max}}, {{x_u, y_max}}), right_tilt,
            Edge::segment({{x_u, 0.}}, {{x_u, y_max}}));
  // D0u
  add_rectangle(outer_strip_bounds_[0], outer_strip_bounds_[1]);

  return Domain<2>{std::move(coord_maps), corners,      {}, {},
                   block_names_,          block_groups_};
}

std::vector<DirectionMap<
    2, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
HalfDiskBlend::external_boundary_conditions() const {
  if (equator_boundary_condition_ == nullptr) {
    return {};
  }
  std::vector<DirectionMap<
      2, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
      boundary_conditions{number_of_blocks};
  // Equator (y = 0) faces: core, the +x / -x half wedges, and the strips.
  // The D1 columns touch the equator only at a corner.
  for (const size_t block_id : {0_st, 1_st, 4_st, 10_st, 11_st, 12_st, 13_st}) {
    boundary_conditions[block_id][Direction<2>::lower_eta()] =
        equator_boundary_condition_->get_clone();
  }
  for (const size_t block_id : {3_st, 6_st}) {
    boundary_conditions[block_id][Direction<2>::upper_eta()] =
        equator_boundary_condition_->get_clone();
  }
  // Inner end of the domain (x_in): lower xi of D3v
  boundary_conditions[10][Direction<2>::lower_xi()] =
      outer_boundary_condition_->get_clone();
  // Outer end of the domain (x_out): upper xi of D0u
  boundary_conditions[13][Direction<2>::upper_xi()] =
      outer_boundary_condition_->get_clone();
  // Top of the domain (y_max): upper eta of the columns and the strips
  for (size_t block_id = 7; block_id < number_of_blocks; ++block_id) {
    boundary_conditions[block_id][Direction<2>::upper_eta()] =
        outer_boundary_condition_->get_clone();
  }
  return boundary_conditions;
}

std::vector<std::array<size_t, 2>> HalfDiskBlend::initial_extents() const {
  return initial_number_of_grid_points_;
}

std::vector<std::array<size_t, 2>> HalfDiskBlend::initial_refinement_levels()
    const {
  return initial_refinement_;
}
}  // namespace domain::creators
