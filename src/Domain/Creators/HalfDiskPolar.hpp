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
#include "Domain/CoordinateMaps/PolarSector.hpp"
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
class PolarSector;
template <typename Map1, typename Map2>
class ProductOf2Maps;
}  // namespace CoordinateMaps

template <typename SourceFrame, typename TargetFrame, typename... Maps>
class CoordinateMap;
}  // namespace domain
/// \endcond

namespace domain::creators {
/*!
 * \brief Create a 2D domain in the upper half plane with polar sectors that
 * reach down to the center (no Cartesian core), a box layer from the polar
 * circle to a box, a rectangle on top of the box, and two strips on each side.
 *
 * The three innermost blocks are `CoordinateMaps::PolarSector`s with inner
 * radius zero, linear in the radius and in the angle, whose lower \f$\xi\f$
 * faces all collapse to the center.
 *
 * Blocks are built in "comoving" coordinates $(X, Y)$ with $Y \geq 0$ and
 * placed in the inertial frame by $x = c + s_x X$, $y = s_y Y$ ($c$ =
 * `Center`, $(s_x, s_y)$ = `Scale`). For the self-force problem the particle
 * sits at the center $(X, Y) = (0, 0)$.
 *
 * Blocks (corners in logical order $\xi^-\eta^-, \xi^+\eta^-, \xi^-\eta^+,
 * \xi^+\eta^+$):
 * - 0-2 `PolarUpperX`, `PolarUpperY`, `PolarLowerX`: polar sectors
 *   $\rho \in [0, R]$ ($R$ = `PolarRadius`) with $\varphi$ in
 *   $[0, \pi/4]$, $[\pi/4, 3\pi/4]$, $[3\pi/4, \pi]$. $\xi$ is radial
 *   (outward) and $\eta$ runs counterclockwise. The angular map of the
 *   middle sector `PolarUpperY` is set by `MiddleSectorAngularDistribution`
 *   (linear in $\varphi$ or in $\cos\varphi$, see
 *   `CoordinateMaps::AngularDistribution`); the side sectors are always
 *   linear in $\varphi$, because a cosine map degenerates on the equator.
 * - 3-5 `BoxUpperX`, `BoxUpperY`, `BoxLowerX`: box layer, Coons patches
 *   (`CoordinateMaps::CoonsPatch`) with the same angular split. The left
 *   ($\xi^-$) edge is the $R$ arc with the same angular parameterization as
 *   the adjacent polar sector (so `BoxUpperY` follows
 *   `MiddleSectorAngularDistribution`), the right ($\xi^+$) edge is the box
 *   face, and the bottom/top edges are the rays from the arc points to the
 *   box corners (or the equator). As in the polar sectors, $\xi$ points
 *   outward and $\eta$ runs counterclockwise.
 * - 6 `D1Box`: $[x_-, x_+] \times [y_\mathrm{top}, y_\mathrm{max}]$ with
 *   $x_\pm = c \pm s_x L$, $y_\mathrm{top} = s_y L$ ($L$ = `BoxHalfLength`).
 * - 7-14 `D3vLower`, `D3vUpper`, `D3tLower`, `D3tUpper`, `D0tLower`,
 *   `D0tUpper`, `D0uLower`, `D0uUpper`: the strips
 *   $[x_\mathrm{in}, x_v]$ (D3v), $[x_v, x_-]$ (D3t), $[x_+, x_u]$ (D0t) and
 *   $[x_u, x_\mathrm{out}]$ (D0u), with $[x_\mathrm{in}, x_v]$ =
 *   `InnerStripBounds` and $[x_u, x_\mathrm{out}]$ = `OuterStripBounds`.
 *   Every strip is split into $[0, y_\mathrm{top}]$ (Lower) and
 *   $[y_\mathrm{top}, y_\mathrm{max}]$ (Upper), $y_\mathrm{max}$ =
 *   `UpperBound`.
 *
 * Polar rings: if `PolarRadius` is a list \f$[\rho_1, \dots, \rho_K = R]\f$
 * with \f$K > 1\f$, the polar layer is made of \f$K\f$ rings with the same
 * angular split and angular maps, ring \f$i\f$ covering \f$\rho \in
 * [\rho_i, \rho_{i+1}]\f$ (\f$\rho_0 = 0\f$). Ring 0 stays blocks 0-2 (it
 * reaches the center), named `PolarRing0UpperX` etc.; rings \f$i \geq 1\f$
 * are appended as blocks \f$15 + 3(i-1) + \{0, 1, 2\}\f$. Each ring is a
 * block group `PolarRing<i>`, and `PolarLayer` holds all rings, so every ring
 * can get its own resolution and AMR settings. Their equator faces get
 * `EquatorBoundaryCondition` like the polar sectors of ring 0.
 *
 * Block groups: "PolarLayer", "BoxLayer", "D3v", "D3t", "D0t", "D0u".
 * `D1Box` is addressed by its block name.
 *
 * The particle is represented by a separate vertex on each of the four rays
 * $\varphi = 0, \pi/4, 3\pi/4, \pi$, so the collapsed faces are not matched as
 * neighbors. They are external boundaries and get `OuterBoundaryCondition`;
 * since the face has zero length, the boundary condition should not
 * contribute (use `None`).
 *
 * External boundaries: the faces on $y = 0$ get `EquatorBoundaryCondition`
 * (lower $\eta$ of blocks 0, 3, 7, 9, 11, 13; upper $\eta$ of blocks 2
 * and 5). `OuterBoundaryCondition`: the
 * collapsed faces (lower $\xi$ of 0-2), lower $\xi$ of 7-8 ($x_\mathrm{in}$),
 * upper $\xi$ of 13-14 ($x_\mathrm{out}$), and upper $\eta$ of 6, 8, 10, 12,
 * 14 ($y_\mathrm{max}$).
 */
class HalfDiskPolar : public DomainCreator<2> {
 private:
  using Affine = CoordinateMaps::Affine;
  using Affine2D = CoordinateMaps::ProductOf2Maps<Affine, Affine>;

 public:
  using maps_list = tmpl::list<
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial, Affine2D>,
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial,
                            CoordinateMaps::PolarSector>,
      domain::CoordinateMap<Frame::BlockLogical, Frame::Inertial,
                            CoordinateMaps::CoonsPatch, Affine2D>>;

  struct PolarRadius {
    using type = std::variant<double, std::vector<double>>;
    static constexpr Options::String help = {
        "Outer radius R of the polar sectors (comoving coordinates), or an "
        "increasing list of ring radii [rho_1, ..., rho_K = R]. The polar "
        "sectors cover rho in [0, R]; the box layer covers R to the box. With "
        "a list, the polar layer is made of K rings of blocks, ring i covering "
        "[rho_i, rho_(i+1)] (rho_0 = 0), so that every ring can have its own "
        "resolution and AMR settings."};
  };

  struct BoxHalfLength {
    using type = double;
    static constexpr Options::String help = {
        "Half-length L of the box in comoving coordinates: the box layer "
        "maps the PolarRadius circle to the lines X = +-L and Y = L."};
  };

  struct Center {
    using type = double;
    static constexpr Options::String help = {
        "Inertial x-coordinate of the center (e.g. the orbital radius)."};
  };

  struct Scale {
    using type = std::array<double, 2>;
    static constexpr Options::String help = {
        "Scale factors [s_x, s_y] from comoving to inertial coordinates: "
        "x = Center + s_x X, y = s_y Y."};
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
        "Inertial y-coordinate of the top of the domain (the pole). D1Box "
        "covers [y_top, UpperBound] above the box (y_top = s_y "
        "BoxHalfLength), and every strip is split at y_top."};
  };

  struct MiddleSectorAngularDistribution {
    using type = CoordinateMaps::AngularDistribution;
    static constexpr Options::String help = {
        "Angular map of the middle polar sector (phi in [pi/4, 3pi/4]) and of "
        "the box-layer block outside it: 'Linear' (phi linear in the logical "
        "coordinate) or 'Cosine' (cos(phi) linear in the logical coordinate). "
        "The side sectors at the equator are always Linear."};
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
        "inner and outer ends of the strips (x_inner, x_outer), the top of "
        "the domain (UpperBound), and the collapsed faces of the polar sectors "
        "at the center (zero length; use a condition that adds nothing, e.g. "
        "None).";
    using type = std::unique_ptr<BoundaryConditionsBase>;
  };

  using basic_options =
      tmpl::list<PolarRadius, BoxHalfLength, Center, Scale, InnerStripBounds,
                 OuterStripBounds, UpperBound, MiddleSectorAngularDistribution,
                 InitialRefinement, InitialGridPoints>;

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
      "Creates a 2D domain (y >= 0) with 15 Blocks (plus 3 per additional "
      "polar ring): three polar sectors that "
      "reach down to the center (linear in radius and angle, no Cartesian "
      "core), a box layer of three Coons patches from the polar circle to the "
      "box X = +-L, Y = L, a rectangle on top of the box, and two strips on "
      "each side of the box (each split into a lower and an upper block)."};

  HalfDiskPolar(typename PolarRadius::type polar_radius,
                typename BoxHalfLength::type box_half_length,
                typename Center::type center, typename Scale::type scale,
                typename InnerStripBounds::type inner_strip_bounds,
                typename OuterStripBounds::type outer_strip_bounds,
                typename UpperBound::type upper_bound,
                typename MiddleSectorAngularDistribution::type
                    middle_sector_angular_distribution,
                const typename InitialRefinement::type& initial_refinement,
                const typename InitialGridPoints::type&
                    initial_number_of_grid_points,
                std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
                    equator_boundary_condition = nullptr,
                std::unique_ptr<domain::BoundaryConditions::BoundaryCondition>
                    outer_boundary_condition = nullptr,
                const Options::Context& context = {});

  HalfDiskPolar() = default;
  HalfDiskPolar(const HalfDiskPolar&) = delete;
  HalfDiskPolar(HalfDiskPolar&&) = default;
  HalfDiskPolar& operator=(const HalfDiskPolar&) = delete;
  HalfDiskPolar& operator=(HalfDiskPolar&&) = default;
  ~HalfDiskPolar() override = default;

  Domain<2> create_domain() const override;

  /// Number of polar rings (1 if `PolarRadius` is a single number)
  size_t number_of_polar_rings() const { return polar_radii_.size(); }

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
  // 15 blocks with a single polar ring, plus 3 per additional ring
  size_t number_of_blocks_{15};

  // Outer radii of the polar rings, increasing; the last one is R
  std::vector<double> polar_radii_{};
  typename BoxHalfLength::type box_half_length_{};
  typename Center::type center_{};
  typename Scale::type scale_{};
  typename InnerStripBounds::type inner_strip_bounds_{};
  typename OuterStripBounds::type outer_strip_bounds_{};
  typename UpperBound::type upper_bound_{};
  typename MiddleSectorAngularDistribution::type
      middle_sector_angular_distribution_{
          CoordinateMaps::AngularDistribution::Linear};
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
