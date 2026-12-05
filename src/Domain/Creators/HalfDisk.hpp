// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <vector>

#include "Domain/BoundaryConditions/BoundaryCondition.hpp"
#include "Domain/BoundaryConditions/GetBoundaryConditionsBase.hpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Options/Context.hpp"
#include "Options/String.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
namespace domain {
namespace CoordinateMaps {
class Affine;
template <typename Map1, typename Map2>
class ProductOf2Maps;
template <size_t Dim>
class Wedge;
}  // namespace CoordinateMaps

template <typename SourceFrame, typename TargetFrame, typename... Maps>
class CoordinateMap;
}  // namespace domain
/// \endcond

namespace domain::creators {
/*!
 * \brief Create a 2D domain in the upper half plane: a half-square core
 * surrounded by three layers of wedges (square to circle, circle to circle,
 * circle to square), a rectangle on top, and two strips on each side.
 *
 * Blocks are built in "comoving" coordinates $(X, Y)$ with $Y \geq 0$ and then
 * placed in the inertial frame by the affine map
 * \f{align*}
 *   x = c + s_x X, \qquad y = s_y Y,
 * \f}
 * where $c$ is `Center` and $(s_x, s_y)$ is `Scale`. For the self-force
 * problem $x = r$, $y = \cos\theta$, $c = r_0$ and the particle sits at
 * $(X, Y) = (0, 0)$, the midpoint of the core's bottom edge.
 *
 * Blocks (corners in logical order $\xi^-\eta^-, \xi^+\eta^-, \xi^-\eta^+,
 * \xi^+\eta^+$; vertices 0-3 are the core corners, 4-7 lie on the circle):
 * - 0 `Core`: half-square $X \in [-a, a]$, $Y \in [0, a]$,
 *   $a = R_\mathrm{in}/\sqrt{2}$. Corners {0, 1, 2, 3}.
 * - 1 `WedgeUpperX`: +x wedge, upper half only (angles 0 to 45 degrees).
 *   Corners {1, 5, 3, 7}.
 * - 2 `WedgeUpperY`: full +y wedge (45 to 135 degrees). Corners {3, 7, 2, 6}.
 * - 3 `WedgeLowerX`: -x wedge, lower logical half only (135 to 180 degrees).
 *   Corners {2, 6, 0, 4}.
 * - 4-6 `PolarUpperX`, `PolarUpperY`, `PolarLowerX`: the polar layer, same
 *   angular split and orientations as blocks 1-3, between the circles
 *   $R_\mathrm{out}$ and $R_\mathrm{polar}$ (vertices 8-11, same order as 4-7).
 * - 7-9 `BoxUpperX`, `BoxUpperY`, `BoxLowerX`: the box layer, same angular
 *   split and orientations, from the $R_\mathrm{polar}$ circle to the box
 *   $X = \pm L$, $Y = L$ with $L$ = `BoxHalfLength` (vertices 12-15 at
 *   $(-L, 0), (L, 0), (-L, L), (L, L)$).
 *
 * The remaining blocks are affine and are defined directly in inertial
 * coordinates $(x, y)$, with $\xi$ along $x$ and $\eta$ along $y$. With
 * $x_\pm = c \pm s_x L$ (the box edges), $y_\mathrm{top} = s_y L$ (the box
 * top), $[x_\mathrm{in}, x_v]$ = `InnerStripBounds`,
 * $[x_u, x_\mathrm{out}]$ = `OuterStripBounds` and $y_\mathrm{max}$ =
 * `UpperBound` (vertices 16-29, see `create_domain`):
 * - 10 `D1Box`: $[x_-, x_+] \times [y_\mathrm{top}, y_\mathrm{max}]$.
 * - 11-12 `D3vLower`, `D3vUpper`: $[x_\mathrm{in}, x_v]$.
 * - 13-14 `D3tLower`, `D3tUpper`: $[x_v, x_-]$.
 * - 15-16 `D0tLower`, `D0tUpper`: $[x_+, x_u]$.
 * - 17-18 `D0uLower`, `D0uUpper`: $[x_u, x_\mathrm{out}]$.
 * Every strip is split into $[0, y_\mathrm{top}]$ (Lower) and
 * $[y_\mathrm{top}, y_\mathrm{max}]$ (Upper), so each block face meets exactly
 * one neighbor.
 *
 * In every wedge $\xi$ is radial (outward) and $\eta$ runs counterclockwise,
 * as in `Disk`. Blocks 1-3 (the thin layer) have a flat inner face (matching
 * the core) and a circular outer face of radius $R_\mathrm{out}$; their radial
 * distribution is always linear. Blocks 4-6 (the polar layer) are circular on
 * both faces and use `PolarRadialDistribution`. Blocks 7-9 (the box layer)
 * have a circular inner face and a flat outer face through the box corners
 * (radius $\sqrt{2} L$); their radial distribution is always linear.
 *
 * Block groups: "Wedges" (thin layer), "PolarLayer", "BoxLayer", "D3v",
 * "D3t", "D0t" and "D0u". The core and `D1Box` are single blocks, addressed by
 * their block names (a group with the same name as a block is not allowed).
 *
 * External boundaries: the faces on $y = 0$ get `EquatorBoundaryCondition`
 * (lower $\eta$ of blocks 0, 1, 4, 7, 11, 13, 15, 17; upper $\eta$ of blocks
 * 3, 6, 9). All other external faces get `OuterBoundaryCondition`: lower
 * $\xi$ of 11-12 ($x_\mathrm{in}$), upper $\xi$ of 17-18 ($x_\mathrm{out}$),
 * and upper $\eta$ of 10, 12, 14, 16, 18 ($y_\mathrm{max}$).
 *
 * \note Equiangular maps are not supported: the core is affine, and only the
 * non-equiangular wedge matches an affine core on the half-wedge faces. All
 * other layers must then also be non-equiangular so that neighboring layers
 * share the same angular parameterization on their common circle. This also
 * makes the outer box faces affine in $\eta$, so they can match affine blocks.
 */
class HalfDisk : public DomainCreator<2> {
 private:
  using Affine = CoordinateMaps::Affine;
  using Affine2D = CoordinateMaps::ProductOf2Maps<Affine, Affine>;

 public:
  using maps_list = tmpl::list<
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial, Affine2D>,
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial,
                            CoordinateMaps::Wedge<2>, Affine2D>>;

  struct InnerRadius {
    using type = double;
    static constexpr Options::String help = {
        "Radius of the circle through the corners of the (full) core square, "
        "in comoving coordinates. The core half-side is InnerRadius/sqrt(2)."};
  };

  struct OuterRadius {
    using type = double;
    static constexpr Options::String help = {
        "Radius of the circle between the thin (square-to-circle) layer and "
        "the polar layer, in comoving coordinates."};
  };

  struct PolarOuterRadius {
    using type = double;
    static constexpr Options::String help = {
        "Outer radius of the polar (circle-to-circle) layer, in comoving "
        "coordinates."};
  };

  struct BoxHalfLength {
    using type = double;
    static constexpr Options::String help = {
        "Half-length L of the box in comoving coordinates: the box layer "
        "maps the PolarOuterRadius circle to the lines X = +-L and Y = L."};
  };

  struct PolarRadialDistribution {
    using type = CoordinateMaps::Distribution;
    static constexpr Options::String help = {
        "Radial distribution of grid points in the polar layer: Linear, "
        "Logarithmic or Inverse. (The thin layer is always Linear because it "
        "changes sphericity.)"};
  };

  struct InnerStripBounds {
    using type = std::array<double, 2>;
    static constexpr Options::String help = {
        "Inertial x-bounds [x_inner, x_split] of the strips left of the box: "
        "D3v covers [x_inner, x_split] and D3t covers [x_split, x_-], where "
        "x_- = Center - s_x BoxHalfLength is the left edge of the box."};
  };

  struct OuterStripBounds {
    using type = std::array<double, 2>;
    static constexpr Options::String help = {
        "Inertial x-bounds [x_split, x_outer] of the strips right of the box: "
        "D0t covers [x_+, x_split] and D0u covers [x_split, x_outer], where "
        "x_+ = Center + s_x BoxHalfLength is the right edge of the box."};
  };

  struct UpperBound {
    using type = double;
    static constexpr Options::String help = {
        "Inertial y-coordinate of the top of the domain (the pole). The box "
        "D1Box covers [y_top, UpperBound] above the box layer, where "
        "y_top = s_y BoxHalfLength, and every strip is split at y_top into a "
        "Lower and an Upper block."};
  };

  struct Center {
    using type = double;
    static constexpr Options::String help = {
        "Inertial x-coordinate of the disk center (e.g. the orbital radius)."};
  };

  struct Scale {
    using type = std::array<double, 2>;
    static constexpr Options::String help = {
        "Scale factors [s_x, s_y] from comoving to inertial coordinates: "
        "x = Center + s_x X, y = s_y Y."};
  };

  struct InitialRefinement {
    using type =
        std::variant<size_t, std::array<size_t, 2>,
                     std::vector<std::array<size_t, 2>>,
                     std::unordered_map<std::string, std::array<size_t, 2>>>;
    static constexpr Options::String help = {
        "Initial refinement level in [xi, eta]. Specify one of: a single "
        "number, a pair used for every block, a pair for every block, or a "
        "map from block names or block groups to pairs."};
  };

  struct InitialGridPoints {
    using type =
        std::variant<size_t, std::array<size_t, 2>,
                     std::vector<std::array<size_t, 2>>,
                     std::unordered_map<std::string, std::array<size_t, 2>>>;
    static constexpr Options::String help = {
        "Initial number of grid points in [xi, eta]. Specify one of: a single "
        "number, a pair used for every block, a pair for every block, or a "
        "map from block names or block groups to pairs."};
  };

  template <typename BoundaryConditionsBase>
  struct EquatorBoundaryCondition {
    static std::string name() { return "EquatorBoundaryCondition"; }
    static constexpr Options::String help =
        "The boundary condition to impose on the Y = 0 (equator) faces.";
    using type = std::unique_ptr<BoundaryConditionsBase>;
  };

  template <typename BoundaryConditionsBase>
  struct OuterBoundaryCondition {
    static std::string name() { return "OuterBoundaryCondition"; }
    static constexpr Options::String help =
        "The boundary condition to impose on all other external faces: the "
        "inner and outer ends of the strips (x_inner, x_outer) and the top of "
        "the domain (UpperBound).";
    using type = std::unique_ptr<BoundaryConditionsBase>;
  };

  using basic_options =
      tmpl::list<InnerRadius, OuterRadius, PolarOuterRadius, BoxHalfLength,
                 Center, Scale, PolarRadialDistribution, InnerStripBounds,
                 OuterStripBounds, UpperBound, InitialRefinement,
                 InitialGridPoints>;

  template <typename Metavariables>
  using options = tmpl::conditional_t<
      domain::BoundaryConditions::has_boundary_conditions_base_v<
          typename Metavariables::system>,
      tmpl::push_back<
          basic_options,
          EquatorBoundaryCondition<
              domain::BoundaryConditions::get_boundary_conditions_base<
                  typename Metavariables::system>>,
          OuterBoundaryCondition<
              domain::BoundaryConditions::get_boundary_conditions_base<
                  typename Metavariables::system>>>,
      basic_options>;

  static constexpr Options::String help{
      "Creates a 2D domain (y >= 0) with 19 Blocks: a half-square core, a "
      "thin layer of three wedges (two half wedges and one full wedge) whose "
      "inner faces are flat and outer faces are circular, a polar layer of "
      "three circle-to-circle wedges, a box layer of three circle-to-square "
      "wedges whose outer faces form the box X = +-L, Y = L, a rectangle on "
      "top of the box, and two strips on each side of the box (each split "
      "into a lower and an upper block). The wedges are built in comoving "
      "coordinates and placed by x = Center + s_x X, y = s_y Y."};

  HalfDisk(typename InnerRadius::type inner_radius,
           typename OuterRadius::type outer_radius,
           typename PolarOuterRadius::type polar_outer_radius,
           typename BoxHalfLength::type box_half_length,
           typename Center::type center, typename Scale::type scale,
           typename PolarRadialDistribution::type polar_radial_distribution,
           typename InnerStripBounds::type inner_strip_bounds,
           typename OuterStripBounds::type outer_strip_bounds,
           typename UpperBound::type upper_bound,
           const typename InitialRefinement::type& initial_refinement,
           const typename InitialGridPoints::type&
               initial_number_of_grid_points,
           std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
               equator_boundary_condition = nullptr,
           std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
               outer_boundary_condition = nullptr,
           const Options::Context& context = {});

  HalfDisk() = default;
  HalfDisk(const HalfDisk&) = delete;
  HalfDisk(HalfDisk&&) = default;
  HalfDisk& operator=(const HalfDisk&) = delete;
  HalfDisk& operator=(HalfDisk&&) = default;
  ~HalfDisk() override = default;

  Domain<2> create_domain() const override;

  std::vector<DirectionMap<
      2, std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>>>
  external_boundary_conditions() const override;

  std::vector<std::array<size_t, 2>> initial_extents() const override;

  std::vector<std::array<size_t, 2>> initial_refinement_levels() const override;

  std::vector<std::string> block_names() const override { return block_names_; }

  std::unordered_map<std::string, std::unordered_set<std::string>>
  block_groups() const override {
    return block_groups_;
  }

 private:
  static constexpr size_t number_of_blocks = 19;

  typename InnerRadius::type inner_radius_{};
  typename OuterRadius::type outer_radius_{};
  typename PolarOuterRadius::type polar_outer_radius_{};
  typename BoxHalfLength::type box_half_length_{};
  typename Center::type center_{};
  typename Scale::type scale_{};
  typename PolarRadialDistribution::type polar_radial_distribution_{};
  typename InnerStripBounds::type inner_strip_bounds_{};
  typename OuterStripBounds::type outer_strip_bounds_{};
  typename UpperBound::type upper_bound_{};
  // Expanded over all blocks in the constructor
  std::vector<std::array<size_t, 2>> initial_refinement_{};
  std::vector<std::array<size_t, 2>> initial_number_of_grid_points_{};
  std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
      equator_boundary_condition_;
  std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
      outer_boundary_condition_;
  std::vector<std::string> block_names_;
  std::unordered_map<std::string, std::unordered_set<std::string>>
      block_groups_;
};
}  // namespace domain::creators
