// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Domain/Creators/HalfDiskPolar.hpp"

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
#include "Domain/CoordinateMaps/PolarSector.hpp"
#include "Domain/CoordinateMaps/ProductMaps.hpp"
#include "Domain/CoordinateMaps/ProductMaps.tpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/ExpandOverBlocks.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Options/ParseError.hpp"
#include "Utilities/Gsl.hpp"
#include "Utilities/Literals.hpp"

namespace Frame {
struct Inertial;
struct BlockLogical;
}  // namespace Frame

namespace domain::creators {
HalfDiskPolar::HalfDiskPolar(
    typename PolarRadius::type polar_radius,
    typename BoxHalfLength::type box_half_length,
    typename Center::type center, typename Scale::type scale,
    typename InnerStripBounds::type inner_strip_bounds,
    typename OuterStripBounds::type outer_strip_bounds,
    typename UpperBound::type upper_bound,
    typename MiddleSectorAngularDistribution::type
        middle_sector_angular_distribution,
    const typename InitialRefinement::type& initial_refinement,
    const typename InitialGridPoints::type& initial_number_of_grid_points,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
        equator_boundary_condition,
    std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
        outer_boundary_condition,
    const Options::Context& context)
    : box_half_length_(box_half_length),
      center_(center),
      scale_(scale),
      inner_strip_bounds_(inner_strip_bounds),
      outer_strip_bounds_(outer_strip_bounds),
      upper_bound_(upper_bound),
      middle_sector_angular_distribution_(middle_sector_angular_distribution),
      equator_boundary_condition_(std::move(equator_boundary_condition)),
      outer_boundary_condition_(std::move(outer_boundary_condition)) {
  if (std::holds_alternative<double>(polar_radius)) {
    polar_radii_ = {std::get<double>(polar_radius)};
  } else {
    polar_radii_ = std::get<std::vector<double>>(polar_radius);
  }
  if (polar_radii_.empty()) {
    PARSE_ERROR(context, "PolarRadius needs at least one radius.");
  }
  if (polar_radii_.front() <= 0.) {
    PARSE_ERROR(context, "PolarRadius must be positive.");
  }
  for (size_t i = 1; i < polar_radii_.size(); ++i) {
    if (polar_radii_[i] <= polar_radii_[i - 1]) {
      PARSE_ERROR(context, "The ring radii in PolarRadius must be increasing.");
    }
  }
  number_of_blocks_ = 15 + 3 * (polar_radii_.size() - 1);
  // The circle must lie strictly inside the box (it would touch the box at
  // the equator and at the top midpoint if PolarRadius == BoxHalfLength)
  if (box_half_length_ <= polar_radii_.back()) {
    PARSE_ERROR(context, "BoxHalfLength must be larger than PolarRadius.");
  }
  if (scale_[0] <= 0. or scale_[1] <= 0.) {
    PARSE_ERROR(context, "Scale factors must be positive.");
  }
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

  block_names_ = {"PolarUpperX", "PolarUpperY", "PolarLowerX", "BoxUpperX",
                  "BoxUpperY",   "BoxLowerX",   "D1Box",       "D3vLower",
                  "D3vUpper",    "D3tLower",    "D3tUpper",    "D0tLower",
                  "D0tUpper",    "D0uLower",    "D0uUpper"};
  for (size_t i = 0; i < 3; ++i) {
    block_groups_["PolarLayer"].insert(block_names_[i]);
    block_groups_["BoxLayer"].insert(block_names_[i + 3]);
  }
  // Polar rings: with more than one ring, ring 0 (blocks 0-2, reaching the
  // center) is renamed PolarRing0UpperX etc., and ring i >= 1 is appended as
  // blocks 15 + 3 (i - 1) + {0, 1, 2}. Every ring is a group PolarRing<i>, and
  // PolarLayer holds all of them.
  if (polar_radii_.size() > 1) {
    const std::array<std::string, 3> sector_names{
        {"UpperX", "UpperY", "LowerX"}};
    for (size_t ring = 0; ring < polar_radii_.size(); ++ring) {
      const std::string group = "PolarRing" + std::to_string(ring);
      for (size_t s = 0; s < 3; ++s) {
        const std::string name = group + gsl::at(sector_names, s);
        if (ring == 0) {
          block_groups_["PolarLayer"].erase(block_names_[s]);
          block_names_[s] = name;
        } else {
          block_names_.push_back(name);
        }
        block_groups_["PolarLayer"].insert(name);
        block_groups_[group].insert(name);
      }
    }
  }
  // Strips: groups D3v, D3t, D0t, D0u, each {<group>Lower, <group>Upper}.
  // D1Box (block 6) is a single block, addressed by its name.
  for (const auto& [group, first_block] :
       std::array<std::pair<std::string, size_t>, 4>{
           {{"D3v", 7}, {"D3t", 9}, {"D0t", 11}, {"D0u", 13}}}) {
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

Domain<2> HalfDiskPolar::create_domain() const {
  using CoonsPatch = CoordinateMaps::CoonsPatch;
  using Edge = CoonsPatch::Edge;
  using PolarSector = CoordinateMaps::PolarSector;

  // Vertices:
  // 0-3: the particle (center), once per ray phi = 0, 45, 135, 180 degrees.
  //   Separate ids keep the collapsed lower-xi faces of the polar sectors
  //   from being matched as neighbors (they share only one vertex), while
  //   the radial faces between sectors share {ray vertex, arc vertex}.
  // 4-7: on the R circle at 0, 45, 135, 180 degrees;
  // 8-11: box points (L,0), (L,L), (-L,L), (-L,0), i.e. in inertial
  //   coordinates (x_+,0), (x_+,y_top), (x_-,y_top), (x_-,0);
  // 12-13: top of the box column, (x_+,y_max), (x_-,y_max);
  // 14-16 at x_in, 17-19 at x_v, 20-22 at x_u, 23-25 at x_out,
  //   each at y = 0, y_top, y_max.
  // 26 + 4 j + {0, 1, 2, 3}: with several polar rings, on the circle of the
  //   outer radius of ring j < K - 1 at 0, 45, 135, 180 degrees (the outer
  //   radius of the last ring is R, vertices 4-7).
  std::vector<std::array<size_t, 4>> corners{
      {{0, 4, 1, 5}},      // PolarUpperX: phi in [0, 45]
      {{1, 5, 2, 6}},      // PolarUpperY: phi in [45, 135]
      {{2, 6, 3, 7}},      // PolarLowerX: phi in [135, 180]
      {{4, 8, 5, 9}},      // BoxUpperX
      {{5, 9, 6, 10}},     // BoxUpperY
      {{6, 10, 7, 11}},    // BoxLowerX
      {{10, 9, 13, 12}},   // D1Box
      {{14, 17, 15, 18}},  // D3vLower
      {{15, 18, 16, 19}},  // D3vUpper
      {{17, 11, 18, 10}},  // D3tLower
      {{18, 10, 19, 13}},  // D3tUpper
      {{8, 20, 9, 21}},    // D0tLower
      {{9, 21, 12, 22}},   // D0tUpper
      {{20, 23, 21, 24}},  // D0uLower
      {{21, 24, 22, 25}}   // D0uUpper
  };
  const size_t num_rings = polar_radii_.size();
  const auto circle_vertex = [&num_rings](const size_t ring,
                                          const size_t ray) -> size_t {
    return ring + 1 == num_rings ? 4 + ray : 26 + 4 * ring + ray;
  };
  // Ring 0 (blocks 0-2): from the center to its outer radius
  for (size_t s = 0; s < 3; ++s) {
    corners[s] = {{s, circle_vertex(0, s), s + 1, circle_vertex(0, s + 1)}};
  }
  // Rings 1, ..., K - 1 (blocks 15, ...): between two circles
  for (size_t ring = 1; ring < num_rings; ++ring) {
    for (size_t s = 0; s < 3; ++s) {
      corners.push_back({{circle_vertex(ring - 1, s), circle_vertex(ring, s),
                          circle_vertex(ring - 1, s + 1),
                          circle_vertex(ring, s + 1)}});
    }
  }

  // Comoving (X, Y) -> inertial (x, y) = (center + s_x X, s_y Y)
  const Affine2D to_inertial{Affine{-1., 1., center_ - scale_[0],
                                    center_ + scale_[0]},
                             Affine{-1., 1., -scale_[1], scale_[1]}};

  std::vector<std::unique_ptr<
      domain::CoordinateMapBase<Frame::BlockLogical, Frame::Inertial, 2>>>
      coord_maps{};
  coord_maps.reserve(number_of_blocks_);

  // Angular split shared by the polar sectors and the box layer
  const std::array<double, 4> phis{{0., 0.25 * M_PI, 0.75 * M_PI, M_PI}};

  // Angular map of each sector: only the middle one (away from the equator,
  // where a cosine map would degenerate) can be Cosine
  using AngularDistribution = CoordinateMaps::AngularDistribution;
  const std::array<AngularDistribution, 3> angular_distributions{
      {AngularDistribution::Linear, middle_sector_angular_distribution_,
       AngularDistribution::Linear}};

  // Polar sectors: a single map from logical to inertial coordinates (the
  // scaling is part of PolarSector so that the inverse Jacobian stays free of
  // NaNs on the collapsed face)
  for (size_t i = 0; i < 3; ++i) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            PolarSector{0., polar_radii_.front(), gsl::at(phis, i),
                        gsl::at(phis, i + 1), {{center_, 0.}}, scale_,
                        gsl::at(angular_distributions, i)}));
  }

  // Box layer: Coons patches in comoving coordinates. Left (xi = -1) = R arc,
  // parameterized like the adjacent polar sector's outer face (linear in phi,
  // or in cos(phi) for a Cosine middle sector), right = box face,
  // bottom/top = rays from the arc points to the box points (or the equator).
  // So xi points outward and eta counterclockwise, as in the polar sectors
  // (right-handed; with the arc as bottom edge the frame is left-handed).
  const double r = polar_radii_.back();
  const double l = box_half_length_;
  const std::array<double, 2> origin{{0., 0.}};
  const auto make_arc = [&origin, &r, &phis,
                         &angular_distributions](const size_t i) {
    return gsl::at(angular_distributions, i) == AngularDistribution::Cosine
               ? Edge::cosine_arc(origin, r, gsl::at(phis, i),
                                  gsl::at(phis, i + 1))
               : Edge::circular_arc(origin, r, gsl::at(phis, i),
                                    gsl::at(phis, i + 1));
  };
  const std::array<Edge, 3> arcs{{make_arc(0), make_arc(1), make_arc(2)}};
  // Arc points at 0, 45, 135, 180 degrees, evaluated from the arcs themselves
  // so the Coons corners match exactly. They are taken from the side arcs
  // (always linear in phi); a cosine middle arc meets them to roundoff.
  const std::array<double, 2> arc_0 = arcs[0](0.);
  const std::array<double, 2> arc_45 = arcs[0](1.);
  const std::array<double, 2> arc_135 = arcs[2](0.);
  const std::array<double, 2> arc_180 = arcs[2](1.);
  const std::array<double, 2> box_0{{l, 0.}};
  const std::array<double, 2> box_45{{l, l}};
  const std::array<double, 2> box_135{{-l, l}};
  const std::array<double, 2> box_180{{-l, 0.}};
  const Edge ray_45 = Edge::segment(arc_45, box_45);
  const Edge ray_135 = Edge::segment(arc_135, box_135);
  const auto add_coons = [&coord_maps, &to_inertial](
                             const Edge& bottom, const Edge& top,
                             const Edge& left, const Edge& right) {
    coord_maps.emplace_back(
        make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
            CoonsPatch{bottom, top, left, right}, to_inertial));
  };
  // BoxUpperX: arc 0 -> 45, box face X = L from Y = 0 to L
  add_coons(Edge::segment(arc_0, box_0), ray_45, arcs[0],
            Edge::segment(box_0, box_45));
  // BoxUpperY: arc 45 -> 135, box face Y = L from X = L to -L
  add_coons(ray_45, ray_135, arcs[1], Edge::segment(box_45, box_135));
  // BoxLowerX: arc 135 -> 180, box face X = -L from Y = L to 0
  add_coons(ray_135, Edge::segment(arc_180, box_180), arcs[2],
            Edge::segment(box_135, box_180));

  // Affine blocks outside the box, directly in inertial coordinates with
  // xi along x and eta along y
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

  // Polar rings 1, ..., K - 1 (blocks 15, ...), with the same angular split
  // and angular maps as ring 0, so neighboring rings share their arcs
  for (size_t ring = 1; ring < num_rings; ++ring) {
    for (size_t i = 0; i < 3; ++i) {
      coord_maps.emplace_back(
          make_coordinate_map_base<Frame::BlockLogical, Frame::Inertial>(
              PolarSector{polar_radii_[ring - 1], polar_radii_[ring],
                          gsl::at(phis, i), gsl::at(phis, i + 1),
                          {{center_, 0.}}, scale_,
                          gsl::at(angular_distributions, i)}));
    }
  }

  return Domain<2>{std::move(coord_maps), corners,      {}, {},
                   block_names_,          block_groups_};
}

std::vector<DirectionMap<
    2, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
HalfDiskPolar::external_boundary_conditions() const {
  if (equator_boundary_condition_ == nullptr) {
    return {};
  }
  std::vector<DirectionMap<
      2, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
      boundary_conditions{number_of_blocks_};
  const auto set = [&boundary_conditions](
                       const size_t block_id, const Direction<2>& direction,
                       const domain::BoundaryConditions::BoundaryCondition&
                           boundary_condition) {
    boundary_conditions[block_id][direction] = boundary_condition.get_clone();
  };
  const auto& equator = *equator_boundary_condition_;
  const auto& outer = *outer_boundary_condition_;
  // Equator (y = 0)
  set(0, Direction<2>::lower_eta(), equator);  // PolarUpperX, phi = 0
  set(2, Direction<2>::upper_eta(), equator);  // PolarLowerX, phi = pi
  set(3, Direction<2>::lower_eta(), equator);  // BoxUpperX, (R,0)-(L,0)
  set(5, Direction<2>::upper_eta(), equator);  // BoxLowerX, (-R,0)-(-L,0)
  for (const size_t block_id : {7_st, 9_st, 11_st, 13_st}) {
    set(block_id, Direction<2>::lower_eta(), equator);  // lower strips
  }
  // Polar rings 1, ..., K - 1 (blocks 15, ...): UpperX at phi = 0, LowerX at
  // phi = pi
  for (size_t ring = 1; ring < polar_radii_.size(); ++ring) {
    set(15 + 3 * (ring - 1), Direction<2>::lower_eta(), equator);
    set(15 + 3 * (ring - 1) + 2, Direction<2>::upper_eta(), equator);
  }
  // Collapsed faces of the polar sectors at the center
  for (const size_t block_id : {0_st, 1_st, 2_st}) {
    set(block_id, Direction<2>::lower_xi(), outer);
  }
  // Inner end of the domain (x_in): lower xi of D3v
  for (const size_t block_id : {7_st, 8_st}) {
    set(block_id, Direction<2>::lower_xi(), outer);
  }
  // Outer end of the domain (x_out): upper xi of D0u
  for (const size_t block_id : {13_st, 14_st}) {
    set(block_id, Direction<2>::upper_xi(), outer);
  }
  // Top of the domain (y_max): D1Box and the upper strip blocks
  for (const size_t block_id : {6_st, 8_st, 10_st, 12_st, 14_st}) {
    set(block_id, Direction<2>::upper_eta(), outer);
  }
  return boundary_conditions;
}

std::vector<std::array<size_t, 2>> HalfDiskPolar::initial_extents() const {
  return initial_number_of_grid_points_;
}

std::vector<std::array<size_t, 2>> HalfDiskPolar::initial_refinement_levels()
    const {
  return initial_refinement_;
}
}  // namespace domain::creators
