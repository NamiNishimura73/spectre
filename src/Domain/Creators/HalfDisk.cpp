// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/Creators/HalfDisk.hpp"

#include <array>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include "Domain/Block.hpp"
#include "Domain/BoundaryConditions/Periodic.hpp"
#include "Domain/CoordinateMaps/Affine.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.hpp"
#include "Domain/CoordinateMaps/CoordinateMap.tpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/CoordinateMaps/Wedge.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Structure/OrientationMap.hpp"
#include "Options/ParseError.hpp"

namespace Frame {
struct Inertial;
struct BlockLogical;
}  // namespace Frame

namespace domain::creators {
HalfDisk::HalfDisk(
    typename InnerRadius::type inner_radius,
    typename OuterRadius::type outer_radius, typename Center::type center,
    typename Scale::type scale,
    typename InitialRefinement::type initial_refinement,
    typename InitialGridPoints::type initial_number_of_grid_points,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
        equator_boundary_condition,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
        outer_boundary_condition,
    const Options::Context& context)
    : inner_radius_(inner_radius),
      outer_radius_(outer_radius),
      center_(center),
      scale_(scale),
      initial_refinement_(initial_refinement),
      initial_number_of_grid_points_(initial_number_of_grid_points),
      equator_boundary_condition_(std::move(equator_boundary_condition)),
      outer_boundary_condition_(std::move(outer_boundary_condition)) {
  if (inner_radius_ <= 0.) {
    PARSE_ERROR(context, "InnerRadius must be positive.");
  }
  // The outer circle must lie outside the corners of the core square
  if (outer_radius_ <= inner_radius_) {
    PARSE_ERROR(context, "OuterRadius must be larger than InnerRadius.");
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

  block_names_ = {"Core", "WedgeUpperX", "WedgeUpperY", "WedgeLowerX"};
  block_groups_["Core"].insert("Core");
  for (size_t i = 1; i < number_of_blocks; ++i) {
    block_groups_["Wedges"].insert(block_names_[i]);
  }
}

Domain<2> HalfDisk::create_domain() const {
  using Wedge2D = CoordinateMaps::Wedge<2>;
  using Halves = Wedge2D::WedgeHalves;

  // Vertices: 0-3 core corners (-a,0), (a,0), (-a,a), (a,a);
  // 4-7 on the outer circle at 180, 0, 135, 45 degrees.
  const std::vector<std::array<size_t, 4>> corners{
      {{0, 1, 2, 3}},  // Core
      {{1, 5, 3, 7}},  // +x half wedge
      {{3, 7, 2, 6}},  // +y wedge
      {{2, 6, 0, 4}}   // -x half wedge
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

  // Wedges: flat inner face (sphericity 0), circular outer face (sphericity 1).
  // Orientations as in Disk: xi radial outward, eta counterclockwise.
  constexpr bool equiangular = false;
  const Wedge2D wedge_upper_x{
      inner_radius_,
      outer_radius_,
      0.,
      1.,
      OrientationMap<2>{std::array<Direction<2>, 2>{
          {Direction<2>::upper_xi(), Direction<2>::upper_eta()}}},
      equiangular,
      Halves::UpperOnly};
  const Wedge2D wedge_upper_y{
      inner_radius_,
      outer_radius_,
      0.,
      1.,
      OrientationMap<2>{std::array<Direction<2>, 2>{
          {Direction<2>::lower_eta(), Direction<2>::upper_xi()}}},
      equiangular,
      Halves::Both};
  const Wedge2D wedge_lower_x{
      inner_radius_,
      outer_radius_,
      0.,
      1.,
      OrientationMap<2>{std::array<Direction<2>, 2>{
          {Direction<2>::lower_xi(), Direction<2>::lower_eta()}}},
      equiangular,
      Halves::LowerOnly};

  std::vector<std::unique_ptr<
      domain::CoordinateMapBase<Frame::BlockLogical, Frame::Inertial, 2>>>
      coord_maps{};
  coord_maps.reserve(number_of_blocks);
  coord_maps.emplace_back(
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          core_map));
  coord_maps.emplace_back(
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          wedge_upper_x, to_inertial));
  coord_maps.emplace_back(
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          wedge_upper_y, to_inertial));
  coord_maps.emplace_back(
      make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
          wedge_lower_x, to_inertial));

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
  // Equator (Y = 0) faces
  boundary_conditions[0][Direction<2>::lower_eta()] =
      equator_boundary_condition_->get_clone();
  boundary_conditions[1][Direction<2>::lower_eta()] =
      equator_boundary_condition_->get_clone();
  boundary_conditions[3][Direction<2>::upper_eta()] =
      equator_boundary_condition_->get_clone();
  // Outer circle
  for (size_t block_id = 1; block_id < number_of_blocks; ++block_id) {
    boundary_conditions[block_id][Direction<2>::upper_xi()] =
        outer_boundary_condition_->get_clone();
  }
  return boundary_conditions;
}

std::vector<std::array<size_t, 2>> HalfDisk::initial_extents() const {
  return {number_of_blocks, initial_number_of_grid_points_};
}

std::vector<std::array<size_t, 2>> HalfDisk::initial_refinement_levels()
    const {
  return {number_of_blocks, initial_refinement_};
}
}  // namespace domain::creators
