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
class CoonsPatch;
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
 * surrounded by two layers of wedges (square to circle, circle to circle),
 * three blended (Coons patch) columns above the outer circle, and two strips
 * on each side.
 *
 * This is a variant of `HalfDisk` without the box layer: the region between
 * the outer circle of the polar layer and the top of the domain is covered by
 * three transfinite (`CoordinateMaps::CoonsPatch`) columns whose bottom faces
 * are the three arcs of the polar layer.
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
 * With $R_2$ = `PolarOuterRadius`, the outer circle touches the equator at
 * $X = \pm R_2$, i.e. $x_\pm = c \pm s_x R_2$. The faces between the side
 * columns and the strips start there and are tilted away from the circle,
 * \f{align*}
 *   x(y) = x_\pm \pm w \tanh(y / y_c),
 * \f}
 * with $[w, y_c]$ = `StripTilt`. Without the tilt ($w = 0$) the vertical face
 * would be tangent to the circle at the equator and the Jacobian of the side
 * columns would be singular there. In comoving coordinates the corner angle
 * between the circle and the tilted face is $\arctan(w s_y / (y_c s_x))$.
 *
 * Blocks (corners in logical order $\xi^-\eta^-, \xi^+\eta^-, \xi^-\eta^+,
 * \xi^+\eta^+$):
 * - 0 `Core`: half-square $X \in [-a, a]$, $Y \in [0, a]$,
 *   $a = R_\mathrm{in}/\sqrt{2}$.
 * - 1-3 `WedgeUpperX`, `WedgeUpperY`, `WedgeLowerX`: the thin layer, from the
 *   core to the circle $R_\mathrm{out}$ (as in `HalfDisk`).
 * - 4-6 `PolarUpperX`, `PolarUpperY`, `PolarLowerX`: the polar layer, from
 *   $R_\mathrm{out}$ to $R_2$ (as in `HalfDisk`).
 * - 7 `D1Left`: bottom = arc of $R_2$ from 180 to 135 degrees, left = tilted
 *   face from $X = -R_2$, right = vertical segment $X = -R_2/\sqrt{2}$, top =
 *   $Y = Y_\mathrm{max}$.
 * - 8 `D1Middle`: bottom = arc from 135 to 45 degrees, sides = vertical
 *   segments $X = \mp R_2/\sqrt{2}$, top = $Y = Y_\mathrm{max}$.
 * - 9 `D1Right`: mirror image of `D1Left` (arc from 45 to 0 degrees).
 * - 10 `D3v`: affine, $[x_\mathrm{in}, x_v] \times [0, y_\mathrm{max}]$.
 * - 11 `D3t`: Coons patch between $x = x_v$ and the tilted left face.
 * - 12 `D0t`: Coons patch between the tilted right face and $x = x_u$.
 * - 13 `D0u`: affine, $[x_u, x_\mathrm{out}] \times [0, y_\mathrm{max}]$.
 *
 * Here $[x_\mathrm{in}, x_v]$ = `InnerStripBounds`, $[x_u, x_\mathrm{out}]$ =
 * `OuterStripBounds`, $y_\mathrm{max}$ = `UpperBound` and
 * $Y_\mathrm{max} = y_\mathrm{max} / s_y$. In the blended blocks (7-9, 11,
 * 12) $\xi$ runs along $x$ and $\eta$ along $y$ (upward), as in the affine
 * blocks. Each column face and each strip face meets exactly one neighbor,
 * and shared curved faces use the same edge curve, so the domain is
 * conforming.
 *
 * Block groups: "Wedges" (thin layer), "PolarLayer" and "D1" (the three
 * columns). The core and the strips are single blocks, addressed by their
 * block names.
 *
 * External boundaries: the faces on $y = 0$ get `EquatorBoundaryCondition`
 * (lower $\eta$ of blocks 0, 1, 4, 10-13; upper $\eta$ of blocks 3, 6). All
 * other external faces get `OuterBoundaryCondition`: lower $\xi$ of 10
 * ($x_\mathrm{in}$), upper $\xi$ of 13 ($x_\mathrm{out}$), and upper $\eta$ of
 * 7-13 ($y_\mathrm{max}$).
 *
 * \note As in `HalfDisk`, all wedges are non-equiangular, so that the polar
 * layer's outer face is the radial projection of a straight segment, which
 * `CoordinateMaps::CoonsPatch::Edge::projected_arc` reproduces exactly.
 */
class HalfDiskBlend : public DomainCreator<2> {
 private:
  using Affine = CoordinateMaps::Affine;
  using Affine2D = CoordinateMaps::ProductOf2Maps<Affine, Affine>;

 public:
  using maps_list = tmpl::list<
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial, Affine2D>,
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial,
                            CoordinateMaps::Wedge<2>, Affine2D>,
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial,
                            CoordinateMaps::CoonsPatch, Affine2D>>;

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
        "Outer radius R2 of the polar (circle-to-circle) layer, in comoving "
        "coordinates. The D1 columns sit on this circle and the strips start "
        "at x_+- = Center +- s_x R2."};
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
        "Inertial x-bounds [x_inner, x_split] of the strips left of the D1 "
        "columns: D3v covers [x_inner, x_split] and D3t covers x_split up to "
        "the tilted face x_- - w tanh(y / y_c)."};
  };

  struct OuterStripBounds {
    using type = std::array<double, 2>;
    static constexpr Options::String help = {
        "Inertial x-bounds [x_split, x_outer] of the strips right of the D1 "
        "columns: D0t covers the tilted face x_+ + w tanh(y / y_c) up to "
        "x_split and D0u covers [x_split, x_outer]."};
  };

  struct UpperBound {
    using type = double;
    static constexpr Options::String help = {
        "Inertial y-coordinate of the top of the domain (the pole). Must lie "
        "above the 45-degree points of the PolarOuterRadius circle."};
  };

  struct StripTilt {
    using type = std::array<double, 2>;
    static constexpr Options::String help = {
        "Tilt [w, y_c] of the faces between the side D1 columns and the "
        "strips, in inertial coordinates: x(y) = x_-+ -+ w tanh(y / y_c). Both "
        "must be positive: a vertical face (w = 0) is tangent to the "
        "PolarOuterRadius circle at the equator, which makes the map "
        "singular."};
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
      tmpl::list<InnerRadius, OuterRadius, PolarOuterRadius, Center, Scale,
                 PolarRadialDistribution, InnerStripBounds, OuterStripBounds,
                 UpperBound, StripTilt, InitialRefinement, InitialGridPoints>;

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
      "Creates a 2D domain (y >= 0) with 14 Blocks: a half-square core, a "
      "thin layer of three wedges whose inner faces are flat and outer faces "
      "are circular, a polar layer of three circle-to-circle wedges, three "
      "blended (Coons patch) columns from the polar layer's outer arcs up to "
      "the top of the domain, and two strips on each side. The faces between "
      "the side columns and the strips are tilted near the equator to avoid a "
      "tangent corner. The wedges and columns are built in comoving "
      "coordinates and placed by x = Center + s_x X, y = s_y Y."};

  HalfDiskBlend(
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
          equator_boundary_condition = nullptr,
      std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
          outer_boundary_condition = nullptr,
      const Options::Context& context = {});

  HalfDiskBlend() = default;
  HalfDiskBlend(const HalfDiskBlend&) = delete;
  HalfDiskBlend(HalfDiskBlend&&) = default;
  HalfDiskBlend& operator=(const HalfDiskBlend&) = delete;
  HalfDiskBlend& operator=(HalfDiskBlend&&) = default;
  ~HalfDiskBlend() override = default;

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
  static constexpr size_t number_of_blocks = 14;

  typename InnerRadius::type inner_radius_{};
  typename OuterRadius::type outer_radius_{};
  typename PolarOuterRadius::type polar_outer_radius_{};
  typename Center::type center_{};
  typename Scale::type scale_{};
  typename PolarRadialDistribution::type polar_radial_distribution_{};
  typename InnerStripBounds::type inner_strip_bounds_{};
  typename OuterStripBounds::type outer_strip_bounds_{};
  typename UpperBound::type upper_bound_{};
  typename StripTilt::type strip_tilt_{};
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
