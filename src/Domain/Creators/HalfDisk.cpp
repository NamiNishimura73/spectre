// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/Creators/HalfDisk.hpp"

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
HalfDisk::HalfDisk(
    typename InnerRadius::type inner_radius,
    typename OuterRadius::type outer_radius,
    typename PolarOuterRadius::type polar_outer_radius,
    typename BoxHalfLength::type box_half_length,
    typename Center::type center, typename Scale::type scale,
    typename PolarRadialDistribution::type polar_radial_distribution,
    typename InnerStripBounds::type inner_strip_bounds,
    typename OuterStripBounds::type outer_strip_bounds,
    typename UpperBound::type upper_bound,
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
      box_half_length_(box_half_length),
      center_(center),
      scale_(scale),
      polar_radial_distribution_(polar_radial_distribution),
      inner_strip_bounds_(inner_strip_bounds),
      outer_strip_bounds_(outer_strip_bounds),
      upper_bound_(upper_bound),
      equator_boundary_condition_(std::move(equator_boundary_condition)),
      outer_boundary_condition_(std::move(outer_boundary_condition)) {
  if (inner_radius_ <= 0.) {
    PARSE_ERROR(context, "InnerRadius must be positive.");
  }
  // The outer circle must lie outside the corners of the core square
  if (outer_radius_ <= inner_radius_) {
    PARSE_ERROR(context, "OuterRadius must be larger than InnerRadius.");
  }
  if (polar_outer_radius_ <= outer_radius_) {
    PARSE_ERROR(context, "PolarOuterRadius must be larger than OuterRadius.");
  }
  // The polar circle must lie strictly inside the box (it touches the box at
  // the equator and at the top midpoint if PolarOuterRadius == BoxHalfLength)
  if (box_half_length_ <= polar_outer_radius_) {
    PARSE_ERROR(context,
                "BoxHalfLength must be larger than PolarOuterRadius.");
  }
  // Wedge only supports these radial distributions (and Logarithmic/Inverse
  // only for sphericity 1 on both faces, which holds in the polar layer)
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
  // The strips must line up with the box: x_in < x_v < x_- on the left,
  // x_+ < x_u < x_out on the right, and the top above the box.
  const double x_minus = center_ - scale_[0] * box_half_length_;
  const double x_plus = center_ + scale_[0] * box_half_length_;
  const double y_top = scale_[1] * box_half_length_;
  if (not(inner_strip_bounds_[0] < inner_strip_bounds_[1] and
          inner_strip_bounds_[1] < x_minus)) {
    PARSE_ERROR(context, "InnerStripBounds must be increasing and lie left of "
                         "the box edge x_- = Center - s_x BoxHalfLength = "
                             << x_minus << ".");
  }
  if (not(x_plus < outer_strip_bounds_[0] and
          outer_strip_bounds_[0] < outer_strip_bounds_[1])) {
    PARSE_ERROR(context, "OuterStripBounds must be increasing and lie right "
                         "of the box edge x_+ = Center + s_x BoxHalfLength = "
                             << x_plus << ".");
  }
  if (upper_bound_ <= y_top) {
    PARSE_ERROR(context,
                "UpperBound must be above the top of the box y_top = s_y "
                "BoxHalfLength = "
                    << y_top << ".");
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
                  "PolarUpperX", "PolarUpperY", "PolarLowerX", "BoxUpperX",
                  "BoxUpperY",   "BoxLowerX",   "D1Box",       "D3vLower",
                  "D3vUpper",    "D3tLower",    "D3tUpper",    "D0tLower",
                  "D0tUpper",    "D0uLower",    "D0uUpper"};
  // No "Core" group: a group must not share its name with a block, otherwise
  // ExpandOverBlocks reports a duplicate. The block name "Core" is enough.
  for (size_t i = 1; i < 4; ++i) {
    block_groups_["Wedges"].insert(block_names_[i]);
  }
  for (size_t i = 4; i < 7; ++i) {
    block_groups_["PolarLayer"].insert(block_names_[i]);
  }
  for (size_t i = 7; i < 10; ++i) {
    block_groups_["BoxLayer"].insert(block_names_[i]);
  }
  // Strips: groups D3v, D3t, D0t, D0u, each {<group>Lower, <group>Upper}.
  // D1Box (block 10) is a single block, addressed by its name.
  for (const auto& [group, first_block] :
       std::array<std::pair<std::string, size_t>, 4>{
           {{"D3v", 11}, {"D3t", 13}, {"D0t", 15}, {"D0u", 17}}}) {
    block_groups_[group].insert(block_names_[first_block]);
    block_groups_[group].insert(block_names_[first_block + 1]);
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

Domain<2> HalfDisk::create_domain() const {
  using Wedge2D = CoordinateMaps::Wedge<2>;
  using Halves = Wedge2D::WedgeHalves;

  // Vertices: 0-3 core corners (-a,0), (a,0), (-a,a), (a,a);
  // 4-7 on the R_out circle at 180, 0, 135, 45 degrees;
  // 8-11 on the R_polar circle at 180, 0, 135, 45 degrees;
  // 12-15 on the box: (-L,0), (L,0), (-L,L), (L,L), i.e. in inertial
  //   coordinates (x_-,0), (x_+,0), (x_-,y_top), (x_+,y_top);
  // 16-17 at the top of the box column: (x_-,y_max), (x_+,y_max);
  // 18-20 at x_v, 21-23 at x_in, 24-26 at x_u, 27-29 at x_out,
  //   each at y = 0, y_top, y_max.
  const std::vector<std::array<size_t, 4>> corners{
      {{0, 1, 2, 3}},      // Core
      {{1, 5, 3, 7}},      // +x half wedge (thin layer)
      {{3, 7, 2, 6}},      // +y wedge (thin layer)
      {{2, 6, 0, 4}},      // -x half wedge (thin layer)
      {{5, 9, 7, 11}},     // +x half wedge (polar layer)
      {{7, 11, 6, 10}},    // +y wedge (polar layer)
      {{6, 10, 4, 8}},     // -x half wedge (polar layer)
      {{9, 13, 11, 15}},   // +x half wedge (box layer)
      {{11, 15, 10, 14}},  // +y wedge (box layer)
      {{10, 14, 8, 12}},   // -x half wedge (box layer)
      {{14, 15, 16, 17}},  // D1Box
      {{21, 18, 22, 19}},  // D3vLower
      {{22, 19, 23, 20}},  // D3vUpper
      {{18, 12, 19, 14}},  // D3tLower
      {{19, 14, 20, 16}},  // D3tUpper
      {{13, 24, 15, 25}},  // D0tLower
      {{15, 25, 17, 26}},  // D0tUpper
      {{24, 27, 25, 28}},  // D0uLower
      {{25, 28, 26, 29}}   // D0uUpper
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

  // Orientations as in Disk: xi radial outward, eta counterclockwise. The
  // three angular sectors (+x upper half, +y, -x lower half) are shared by
  // the thin layer and the polar layer.
  // Non-equiangular everywhere: the thin layer must match the affine core,
  // and the polar layer must match the thin layer on the R_out circle.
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
  // Thin layer: flat inner face (sphericity 0), circular outer face
  // (sphericity 1), always linear in the radial direction.
  for (size_t i = 0; i < 3; ++i) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Wedge2D{inner_radius_, outer_radius_, 0., 1.,
                    gsl::at(orientations, i), equiangular, gsl::at(halves, i),
                    CoordinateMaps::Distribution::Linear},
            to_inertial));
  }
  // Polar layer: circular on both faces (sphericity 1), so any of the
  // radial distributions supported by Wedge can be used.
  for (size_t i = 0; i < 3; ++i) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Wedge2D{outer_radius_, polar_outer_radius_, 1., 1.,
                    gsl::at(orientations, i), equiangular, gsl::at(halves, i),
                    polar_radial_distribution_},
            to_inertial));
  }
  // Box layer: circular inner face (sphericity 1), flat outer face
  // (sphericity 0) through the box corners at radius sqrt(2) L, so the outer
  // faces are the lines X = +-L and Y = L. Linear because the sphericity
  // changes. Non-equiangular makes the outer face affine in eta, so it can
  // match an affine box outside.
  for (size_t i = 0; i < 3; ++i) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Wedge2D{polar_outer_radius_, sqrt(2.) * box_half_length_, 1., 0.,
                    gsl::at(orientations, i), equiangular, gsl::at(halves, i),
                    CoordinateMaps::Distribution::Linear},
            to_inertial));
  }

  // Affine blocks outside the box, directly in inertial coordinates with
  // xi along x and eta along y. Their faces on the box edges x = x_-, x_+
  // and y = y_top match the (affine in eta) outer faces of the box layer.
  const double x_minus = center_ - scale_[0] * box_half_length_;
  const double x_plus = center_ + scale_[0] * box_half_length_;
  const double y_top = scale_[1] * box_half_length_;
  const auto add_rectangle = [&coord_maps](const double x_lo, const double x_hi,
                                           const double y_lo,
                                           const double y_hi) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            Affine2D{Affine{-1., 1., x_lo, x_hi},
                     Affine{-1., 1., y_lo, y_hi}}));
  };
  // D1Box
  add_rectangle(x_minus, x_plus, y_top, upper_bound_);
  // Strips, each split at y_top: D3v, D3t, D0t, D0u
  for (const auto& [x_lo, x_hi] : std::array<std::pair<double, double>, 4>{
           {{inner_strip_bounds_[0], inner_strip_bounds_[1]},
            {inner_strip_bounds_[1], x_minus},
            {x_plus, outer_strip_bounds_[0]},
            {outer_strip_bounds_[0], outer_strip_bounds_[1]}}}) {
    add_rectangle(x_lo, x_hi, 0., y_top);
    add_rectangle(x_lo, x_hi, y_top, upper_bound_);
  }

  return Domain<2>{std::move(coord_maps), corners,      {}, {},
                   block_names_,          block_groups_};
}

std::vector<DirectionMap<
    2, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
HalfDisk::external_boundary_conditions() const {
  if (equator_boundary_condition_ == nullptr) {
    return {};
  }
  std::vector<DirectionMap<
      2, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
      boundary_conditions{number_of_blocks};
  // Equator (y = 0) faces: core, the +x / -x half wedges of all layers, and
  // the lower strip blocks
  for (const size_t block_id :
       {0_st, 1_st, 4_st, 7_st, 11_st, 13_st, 15_st, 17_st}) {
    boundary_conditions[block_id][Direction<2>::lower_eta()] =
        equator_boundary_condition_->get_clone();
  }
  for (const size_t block_id : {3_st, 6_st, 9_st}) {
    boundary_conditions[block_id][Direction<2>::upper_eta()] =
        equator_boundary_condition_->get_clone();
  }
  // Inner end of the domain (x_in): lower xi of D3v
  for (const size_t block_id : {11_st, 12_st}) {
    boundary_conditions[block_id][Direction<2>::lower_xi()] =
        outer_boundary_condition_->get_clone();
  }
  // Outer end of the domain (x_out): upper xi of D0u
  for (const size_t block_id : {17_st, 18_st}) {
    boundary_conditions[block_id][Direction<2>::upper_xi()] =
        outer_boundary_condition_->get_clone();
  }
  // Top of the domain (y_max): upper eta of D1Box and the upper strip blocks
  for (const size_t block_id : {10_st, 12_st, 14_st, 16_st, 18_st}) {
    boundary_conditions[block_id][Direction<2>::upper_eta()] =
        outer_boundary_condition_->get_clone();
  }
  // All wedge faces except those on y = 0 are now internal.
  return boundary_conditions;
}

std::vector<std::array<size_t, 2>> HalfDisk::initial_extents() const {
  return initial_number_of_grid_points_;
}

std::vector<std::array<size_t, 2>> HalfDisk::initial_refinement_levels()
    const {
  return initial_refinement_;
}
}  // namespace domain::creators
