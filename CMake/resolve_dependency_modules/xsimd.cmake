# Copyright (c) Facebook, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
include_guard(GLOBAL)

set(VELOX_XSIMD_VERSION 14.3.0)
set(
  VELOX_XSIMD_BUILD_SHA256_CHECKSUM
  b3d50e7a73fbf4642ceef30131c93414901d69eee41c2a5302db650b03e2c792
)
set(
  VELOX_XSIMD_SOURCE_URL
  "https://github.com/xtensor-stack/xsimd/archive/refs/tags/${VELOX_XSIMD_VERSION}.tar.gz"
)

velox_resolve_dependency_url(XSIMD)

message(STATUS "Building xsimd from source")
FetchContent_Declare(
  xsimd
  URL ${VELOX_XSIMD_SOURCE_URL}
  URL_HASH ${VELOX_XSIMD_BUILD_SHA256_CHECKSUM}
)

FetchContent_MakeAvailable(xsimd)
