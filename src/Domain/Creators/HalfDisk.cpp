// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/Creators/HalfDisk.hpp"

#include <array>
#include <cmath>
#include <exception>
#include <memory>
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
                  "BoxUpperY",   "BoxLowerX"};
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
  // 12-15 on the box: (-L,0), (L,0), (-L,L), (L,L).
  const std::vector<std::array<size_t, 4>> corners{
      {{0, 1, 2, 3}},     // Core
      {{1, 5, 3, 7}},     // +x half wedge (thin layer)
      {{3, 7, 2, 6}},     // +y wedge (thin layer)
      {{2, 6, 0, 4}},     // -x half wedge (thin layer)
      {{5, 9, 7, 11}},    // +x half wedge (polar layer)
      {{7, 11, 6, 10}},   // +y wedge (polar layer)
      {{6, 10, 4, 8}},    // -x half wedge (polar layer)
      {{9, 13, 11, 15}},  // +x half wedge (box layer)
      {{11, 15, 10, 14}}, // +y wedge (box layer)
      {{10, 14, 8, 12}}   // -x half wedge (box layer)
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
  // Equator (Y = 0) faces: core, and the +x / -x half wedges of all layers
  for (const size_t block_id : {0_st, 1_st, 4_st, 7_st}) {
    boundary_conditions[block_id][Direction<2>::lower_eta()] =
        equator_boundary_condition_->get_clone();
  }
  for (const size_t block_id : {3_st, 6_st, 9_st}) {
    boundary_conditions[block_id][Direction<2>::upper_eta()] =
        equator_boundary_condition_->get_clone();
  }
  // Outer boundary (the box X = +-L, Y = L): upper xi of the box layer only.
  // The circular faces of the thin and polar layers are internal.
  for (size_t block_id = 7; block_id < 10; ++block_id) {
    boundary_conditions[block_id][Direction<2>::upper_xi()] =
        outer_boundary_condition_->get_clone();
  }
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
