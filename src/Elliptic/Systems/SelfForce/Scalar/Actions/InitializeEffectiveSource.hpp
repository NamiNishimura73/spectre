// Distributed under the MIT License.
// See LICENSE.txt for details.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "DataStructures/DataBox/DataBox.hpp"
#include "DataStructures/DataBox/MetavariablesTag.hpp"
#include "DataStructures/DataBox/PrefixHelpers.hpp"
#include "DataStructures/DataBox/Prefixes.hpp"
#include "DataStructures/TaggedTuple.hpp"
#include "DataStructures/Tags/TempTensor.hpp"
#include "DataStructures/Tensor/EagerMath/Magnitude.hpp"
#include "DataStructures/Variables.hpp"
#include "DataStructures/VariablesTag.hpp"
#include "Domain/BlockLogicalCoordinates.hpp"
#include "Domain/Creators/Tags/Domain.hpp"
#include "Domain/Domain.hpp"
#include "Domain/Structure/Direction.hpp"
#include "Domain/Structure/DirectionMap.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Tags.hpp"
#include "Domain/Tags/FaceNormal.hpp"
#include "Domain/Tags/Faces.hpp"
#include "Elliptic/DiscontinuousGalerkin/Tags.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/AnalyticData/CircularOrbit.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/Equations.hpp"
#include "Elliptic/Systems/SelfForce/Scalar/Tags.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/ApplyMassMatrix.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/MortarHelpers.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/NormalDotFlux.hpp"
#include "NumericalAlgorithms/DiscontinuousGalerkin/Tags.hpp"
#include "NumericalAlgorithms/Spectral/Mesh.hpp"
#include "NumericalAlgorithms/Spectral/Projection.hpp"
#include "NumericalAlgorithms/Spectral/SegmentSize.hpp"
#include "Parallel/AlgorithmExecution.hpp"
#include "ParallelAlgorithms/Amr/Protocols/Projector.hpp"
#include "Utilities/CallWithDynamicType.hpp"
#include "Utilities/ErrorHandling/Error.hpp"
#include "Utilities/MakeWithValue.hpp"
#include "Utilities/TMPL.hpp"

/// \cond
namespace Parallel {
template <typename Metavariables>
struct GlobalCache;
}  // namespace Parallel
/// \endcond

namespace ScalarSelfForce::Actions {

/*!
 * \brief Initialize the effective source and singular field for the scalar
 * self-force problem in a regularized region around the puncture. Replaces
 * 'elliptic::Actions::InitializeFixedSources' in the standard elliptic
 * initialization.
 *
 * \details The regularized region (the worldtube) is the set of blocks given by
 * `Tags::WorldtubeBlocks`, or, if that is 'Auto', the full block containing the
 * puncture. In this region, the `Tags::FieldIsRegularized` is set to true and
 * the effective source and the singular field are set by the
 * ScalarSelfForce::AnalyticData::CircularOrbit class. Outside this region, the
 * fixed source and singular field are set to zero.
 *
 * If `Tags::SeriesSourceRadius` is set, the effective source (but not the
 * singular field) at points closer to the particle than that metric distance
 * is evaluated with the local series expansion.
 */
template <typename System, typename BackgroundTag>
struct InitializeEffectiveSource : tt::ConformsTo<::amr::protocols::Projector> {
 private:
  static constexpr size_t Dim = System::volume_dim;
  using fixed_sources_tag = ::Tags::Variables<
      db::wrap_tags_in<::Tags::FixedSource, typename System::primal_fields>>;
  using singular_vars_tag = ::Tags::Variables<tmpl::list<
      Tags::SingularField,
      ::Tags::deriv<Tags::SingularField, tmpl::size_t<Dim>, Frame::Inertial>>>;
  using singular_vars_on_mortars_tag =
      ::Tags::Variables<tmpl::list<Tags::SingularField,
                                   ::Tags::NormalDotFlux<Tags::SingularField>>>;
  using analytic_tags_list = tmpl::push_back<
      typename fixed_sources_tag::tags_list, Tags::SingularField,
      ::Tags::deriv<Tags::SingularField, tmpl::size_t<Dim>, Frame::Inertial>,
      Tags::BoyerLindquistRadius>;

 public:  // Iterable action
  using const_global_cache_tags =
      tmpl::list<elliptic::dg::Tags::Massive, BackgroundTag,
                 Tags::NullSlicingBlocks<Dim>, Tags::WorldtubeBlocks<Dim>,
                 Tags::SeriesSourceRadius>;
  using simple_tags =
      tmpl::list<fixed_sources_tag, singular_vars_tag,
                 ::Tags::Mortars<singular_vars_on_mortars_tag, Dim>,
                 Tags::BoyerLindquistRadius, Tags::FieldIsRegularized,
                 ::Tags::Mortars<Tags::FieldIsRegularized, Dim>>;
  using compute_tags = tmpl::list<>;

  template <typename DbTagsList, typename... InboxTags, typename Metavariables,
            typename ActionList, typename ParallelComponent>
  static Parallel::iterable_action_return_t apply(
      db::DataBox<DbTagsList>& box,
      const tuples::TaggedTuple<InboxTags...>& /*inboxes*/,
      const Parallel::GlobalCache<Metavariables>& /*cache*/,
      const ElementId<Dim>& /*array_index*/, const ActionList /*meta*/,
      const ParallelComponent* const /*meta*/) {
    db::mutate_apply<InitializeEffectiveSource>(make_not_null(&box));
    return {Parallel::AlgorithmExecution::Continue, std::nullopt};
  }

 public:  // DataBox mutator, amr::protocols::Projector
  using return_tags = simple_tags;
  using argument_tags = tmpl::list<
      domain::Tags::Coordinates<Dim, Frame::Inertial>,
      domain::Tags::Domain<Dim>, domain::Tags::Element<Dim>,
      ::Tags::Mortars<domain::Tags::Coordinates<Dim, Frame::Inertial>, Dim>,
      domain::Tags::Faces<Dim, domain::Tags::FaceNormal<Dim>>,
      ::Tags::Mortars<domain::Tags::Mesh<Dim - 1>, Dim>,
      ::Tags::Mortars<::Tags::MortarSize<Dim - 1>, Dim>, BackgroundTag,
      elliptic::dg::Tags::Massive, domain::Tags::Mesh<Dim>,
      domain::Tags::DetInvJacobian<Frame::ElementLogical, Frame::Inertial>,
      Tags::WorldtubeBlocks<Dim>, Tags::SeriesSourceRadius,
      Parallel::Tags::Metavariables>;

  template <typename Background, typename Metavariables, typename... AmrData>
  static void apply(
      const gsl::not_null<typename fixed_sources_tag::type*> fixed_sources,
      const gsl::not_null<typename singular_vars_tag::type*> singular_vars,
      const gsl::not_null<
          DirectionalIdMap<Dim, typename singular_vars_on_mortars_tag::type>*>
          singular_vars_on_mortars,
      const gsl::not_null<Scalar<DataVector>*> bl_radius,
      const gsl::not_null<bool*> field_is_regularized,
      const gsl::not_null<DirectionalIdMap<Dim, bool>*>
          neighbors_field_is_regularized,
      const tnsr::I<DataVector, Dim>& inertial_coords,
      const Domain<Dim>& domain, const Element<Dim>& element,
      const DirectionalIdMap<Dim, tnsr::I<DataVector, Dim>>&
          all_mortar_inertial_coords,
      const DirectionMap<Dim, tnsr::i<DataVector, Dim>>& face_normals,
      const DirectionalIdMap<Dim, Mesh<Dim - 1>>& mortar_meshes,
      const DirectionalIdMap<Dim, std::array<Spectral::SegmentSize, Dim - 1>>&
          mortar_sizes,
      const Background& background, const bool massive, const Mesh<Dim>& mesh,
      const Scalar<DataVector>& det_inv_jacobian,
      const std::optional<std::vector<size_t>>& worldtube_blocks,
      const std::optional<double>& series_source_radius,
      const Metavariables& /*meta*/, const AmrData&... /*amr_data*/) {
    const auto& circular_orbit =
        dynamic_cast<const ScalarSelfForce::AnalyticData::CircularOrbit&>(
            background);

    // Determine the regularized region (the worldtube)
    const tnsr::I<double, Dim> puncture_pos =
        circular_orbit.puncture_position();
    const auto puncture_in_block =
        [&puncture_pos, &domain](const ElementId<Dim>& element_id) -> bool {
      const auto& block = domain.blocks()[element_id.block_id()];
      const auto block_logical_coords =
          block_logical_coordinates_single_point(puncture_pos, block);
      return block_logical_coords.has_value();
    };
    const auto in_worldtube =
        [&worldtube_blocks,
         &puncture_in_block](const ElementId<Dim>& element_id) -> bool {
      if (worldtube_blocks.has_value()) {
        // Regularize all blocks listed in 'WorldtubeBlocks'
        return std::find(worldtube_blocks->begin(), worldtube_blocks->end(),
                         element_id.block_id()) != worldtube_blocks->end();
      }
      // 'Auto': regularize the full block that contains the puncture
      return puncture_in_block(element_id);
    };
    *field_is_regularized = in_worldtube(element.id());
    // The self-force is read off at the puncture assuming the regular field,
    // so the block containing the puncture must be part of the worldtube.
    if (worldtube_blocks.has_value() and not *field_is_regularized and
        puncture_in_block(element.id())) {
      ERROR_NO_TRACE("Block "
                     << element.id().block_id()
                     << " contains the puncture but is not in "
                        "'WorldtubeBlocks'.");
    }
    neighbors_field_is_regularized->clear();
    for (const auto& [direction, neighbors] : element.neighbors()) {
      for (const auto& neighbor_id : neighbors) {
        const dg::MortarId<Dim> mortar_id{direction, neighbor_id};
        neighbors_field_is_regularized->emplace(mortar_id,
                                                in_worldtube(neighbor_id));
      }
    }

    // Set the effective source if solving for the regular field
    const size_t num_points = mesh.number_of_grid_points();
    if (*field_is_regularized) {
      // The effective source is only needed in the volume; on mortars below
      // only the singular field is used, which never uses the series.
      const auto vars = circular_orbit.variables(
          inertial_coords, analytic_tags_list{}, series_source_radius);
      fixed_sources->initialize(num_points);
      singular_vars->initialize(num_points);
      get<::Tags::FixedSource<Tags::MMode>>(*fixed_sources) =
          get<::Tags::FixedSource<Tags::MMode>>(vars);
      get<Tags::SingularField>(*singular_vars) = get<Tags::SingularField>(vars);
      get<::Tags::deriv<Tags::SingularField, tmpl::size_t<Dim>,
                        Frame::Inertial>>(*singular_vars) =
          get<::Tags::deriv<Tags::SingularField, tmpl::size_t<Dim>,
                            Frame::Inertial>>(vars);
      *bl_radius = get<Tags::BoyerLindquistRadius>(vars);
      // Apply DG mass matrix to the fixed sources if the DG operator is massive
      if (massive) {
        *fixed_sources /= get(det_inv_jacobian);
        ::dg::apply_mass_matrix(fixed_sources, mesh);
      }
    } else {
      *fixed_sources =
          Variables<typename fixed_sources_tag::tags_list>{num_points, 0.};
      *singular_vars =
          Variables<typename singular_vars_tag::tags_list>{num_points, 0.};
      *bl_radius = Scalar<DataVector>{num_points, 0.};
    }

    // Set the singular field and flux on mortars, which is needed to transform
    // between regularized and full fields
    singular_vars_on_mortars->clear();
    for (const auto& [mortar_id, mortar_inertial_coords] :
         all_mortar_inertial_coords) {
      if (*field_is_regularized ==
          neighbors_field_is_regularized->at(mortar_id)) {
        // Both elements solve for the same field. No transformation needed.
        continue;
      }
      const auto vars_on_mortar = circular_orbit.variables(
          mortar_inertial_coords, analytic_tags_list{});
      const auto background_on_mortar = circular_orbit.variables(
          mortar_inertial_coords,
          tmpl::list<Tags::Alpha, Tags::Beta, Tags::Gamma>{});
      auto& singular_vars_on_mortar = (*singular_vars_on_mortars)[mortar_id];
      singular_vars_on_mortar.initialize(
          mortar_inertial_coords.begin()->size());
      get<Tags::SingularField>(singular_vars_on_mortar) =
          get<Tags::SingularField>(vars_on_mortar);
      const auto& deriv_singular_field_on_mortar =
          get<::Tags::deriv<Tags::SingularField, tmpl::size_t<Dim>,
                            Frame::Inertial>>(vars_on_mortar);
      const auto& alpha_on_mortar = get<Tags::Alpha>(background_on_mortar);
      tnsr::I<ComplexDataVector, Dim> singular_field_flux_on_mortar{};
      ScalarSelfForce::fluxes(make_not_null(&singular_field_flux_on_mortar),
                              alpha_on_mortar, deriv_singular_field_on_mortar);
      // Outward unit face normal (Euclidean, as used by the DG operator for
      // this system), projected to the mortar if the mortar is nonconforming.
      // On curved or rotated blocks (e.g. the 'HalfDiskPolar' sectors and box
      // layer) it is not aligned with the logical direction.
      const auto& direction = mortar_id.direction();
      const auto& face_normal = face_normals.at(direction);
      const auto face_mesh = mesh.slice_away(direction.dimension());
      const auto& mortar_mesh = mortar_meshes.at(mortar_id);
      const auto& mortar_size = mortar_sizes.at(mortar_id);
      tnsr::i<DataVector, Dim> mortar_normal{};
      if (Spectral::needs_projection(face_mesh, mortar_mesh, mortar_size)) {
        using normal_tag = ::Tags::Tempi<0, Dim>;
        Variables<tmpl::list<normal_tag>> normal_on_face{
            face_mesh.number_of_grid_points()};
        get<normal_tag>(normal_on_face) = face_normal;
        const auto normal_on_mortar = ::dg::project_to_mortar(
            normal_on_face, face_mesh, mortar_mesh, mortar_size);
        mortar_normal = get<normal_tag>(normal_on_mortar);
        // The projection does not preserve the unit magnitude exactly
        const DataVector normal_magnitude = get(magnitude(mortar_normal));
        for (size_t d = 0; d < Dim; ++d) {
          mortar_normal.get(d) /= normal_magnitude;
        }
      } else {
        mortar_normal = face_normal;
      }
      normal_dot_flux(
          make_not_null(&get<::Tags::NormalDotFlux<Tags::SingularField>>(
              singular_vars_on_mortar)),
          mortar_normal, singular_field_flux_on_mortar);
    }
  }
};

}  // namespace ScalarSelfForce::Actions
