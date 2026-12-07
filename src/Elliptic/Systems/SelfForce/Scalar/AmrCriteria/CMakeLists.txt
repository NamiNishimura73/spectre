# Distributed under the MIT License.
# See LICENSE.txt for details.

set(LIBRARY ScalarSelfForceAmrCriteria)

add_spectre_library(${LIBRARY})

spectre_target_sources(
  ${LIBRARY}
  PRIVATE
  IncreaseResolutionInDimensions.cpp
  RefineAtPuncture.cpp
  RefineAtPunctureInDimensions.cpp
  )

spectre_target_headers(
  ${LIBRARY}
  INCLUDE_DIRECTORY ${CMAKE_SOURCE_DIR}/src
  HEADERS
  IncreaseResolutionInDimensions.hpp
  RefineAtPuncture.hpp
  RefineAtPunctureInDimensions.hpp
  )

target_link_libraries(
  ${LIBRARY}
  PUBLIC
  Amr
  AmrCriteria
  DataStructures
  DomainStructure
  Elliptic
  InitialDataUtilities
  Options
  Parallel
  Serialization
  Utilities
  PRIVATE
  Domain
  ScalarSelfForceAnalyticData
  )
