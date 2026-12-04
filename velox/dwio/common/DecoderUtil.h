/*
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <algorithm>
#include <cstring>
#include <type_traits>

#include <folly/lang/Bits.h>

#include "velox/common/base/Portability.h"
#include "velox/common/memory/RawVector.h"
#include "velox/common/process/ProcessBase.h"
#include "velox/dwio/common/StreamUtil.h"

#if defined(__aarch64__) && !XSIMD_WITH_SVE
#include <arm_neon.h>
#endif

namespace facebook::velox {
// Same as in LazyVector.h.
using RowSet = folly::Range<const int32_t*>;
namespace common {
class AlwaysTrue;
class IsNotNull;
template <typename TFilter, typename T>
static bool applyFilter(TFilter& filter, T value);
} // namespace common
} // namespace facebook::velox

namespace facebook::velox::dwio::common {

// Per-dictionary-index verdict cached by the dictionary filter path. The byte
// values are chosen so the SIMD kernel below tests them from the gathered
// int32: bit 7 (kSuccess) is the sign bit and bit 6 (kUnknown) selects
// unknowns.
enum FilterResult { kUnknown = 0x40, kSuccess = 0x80, kFailure = 0 };

/// SIMD dictionary-filter kernel shared by the DWRF framework
/// StringDictionaryColumnVisitor and the Nimble dictionary filter path. Reads a
/// run of materialized dictionary indices, consults the per-index 'filterCache'
/// to skip indices already known to pass or fail, resolves cache-unknown
/// indices by invoking 'testIndex' (which the kernel then records into
/// 'filterCache' as kSuccess/kFailure), and compacts the passing entries. For
/// each passing entry the corresponding 'rows' value is appended to
/// 'filterHits'; unless 'kFilterOnly' is set, the passing dictionary index is
/// also appended to 'values'. The caller supplies 'rows' already offset to the
/// current position. Returns the updated number of output values.
///
/// Caller-side buffer contracts -- the kernel reads and writes a full SIMD
/// width at the tail and gathers the cache through a misaligned load, none of
/// which is bounds-checked:
///  - 'input' and 'rows' must each have at least kWidth
///    (= xsimd::batch<int32_t>::size) readable elements beyond 'numInput'.
///  - 'filterHits', and unless 'kFilterOnly' also 'values', must have room for
///    at least 'numValues' + 'numInput' + kWidth entries.
///  - 'filterCache' must have >= 3 bytes of valid leading padding, because each
///    verdict is gathered via 'filterCache + index - 3'. The Nimble and Velox
///    callers satisfy this with raw_vector<uint8_t>, whose data() is offset by
///    velox::simd::kPadding (>= 16).
template <bool kFilterOnly, typename TestIndex>
int32_t filterDictionaryRunSimd(
    const int32_t* input,
    int32_t numInput,
    const int32_t* rows,
    uint8_t* filterCache,
    int32_t* filterHits,
    int32_t* values,
    int32_t numValues,
    TestIndex&& testIndex) {
  constexpr int32_t kWidth = xsimd::batch<int32_t>::size;
  for (auto i = 0; i < numInput; i += kWidth) {
    auto indices = xsimd::load_unaligned(input + i);
    xsimd::batch<int32_t> cache;
    // The gather reads each cache byte as the high byte of an int32 via a
    // misaligned load at 'filterCache + index - 3', so for index 0 it touches
    // up to 3 bytes before 'filterCache'. The param is a raw uint8_t*, so this
    // is a caller contract: 'filterCache' must point into a buffer with >= 3
    // bytes of valid leading padding. Both callers satisfy it with
    // raw_vector<uint8_t> (Nimble's DictionaryState::filterCache and velox's
    // ScanState::filterCache), whose data() is always offset by
    // velox::simd::kPadding (>= 16). Mirrors the StringDictionaryColumnVisitor
    // filterCache() - 3 idiom in ColumnVisitors.h.
    auto base = reinterpret_cast<const int32_t*>(filterCache - 3);
    if (i + kWidth > numInput) {
      cache = simd::maskGather<int32_t, int32_t, 1>(
          xsimd::broadcast<int32_t>(0),
          simd::leadingMask<int32_t>(numInput - i),
          base,
          indices);
    } else {
      cache = simd::gather<int32_t, int32_t, 1>(base, indices);
    }
    // The cache byte ends up in the high byte (bits 24-31) of each
    // gathered int32.  Extract unknowns via bit 30 (kUnknown 0x40) and
    // passed via the sign bit (kSuccess 0x80).
    auto unknowns = simd::toBitMask(
        (cache & xsimd::batch<int32_t>(kUnknown << 24)) !=
        xsimd::batch<int32_t>(0));
    auto passed = simd::toBitMask(cache < xsimd::batch<int32_t>(0));
    if (UNLIKELY(unknowns)) {
      uint16_t bits = unknowns;
      while (bits) {
        int index = bits::getAndClearLastSetBit(bits);
        int32_t value = input[i + index];
        if (testIndex(value)) {
          filterCache[value] = FilterResult::kSuccess;
          passed |= 1 << index;
        } else {
          filterCache[value] = FilterResult::kFailure;
        }
      }
    }
    if (!passed) {
      continue;
    } else if (passed == (1 << kWidth) - 1) {
      xsimd::load_unaligned(rows + i).store_unaligned(filterHits + numValues);
      if (!kFilterOnly) {
        indices.store_unaligned(values + numValues);
      }
      numValues += kWidth;
    } else {
      const int32_t numBits = __builtin_popcount(passed);
      simd::filter(xsimd::load_unaligned(rows + i), passed)
          .store_unaligned(filterHits + numValues);
      if (!kFilterOnly) {
        simd::filter(indices, passed).store_unaligned(values + numValues);
      }
      numValues += numBits;
    }
  }
  return numValues;
}

inline int32_t firstNullIndex(const uint64_t* nulls, int32_t numRows) {
  int32_t first = -1;
  bits::testUnsetBits(nulls, 0, numRows, [&](int32_t row) {
    first = row;
    return false;
  });
  return first;
}

// Returns raw bytes because fixed-width page data may be unaligned.
template <typename T>
const char*
fixedWidthValueBytes(const T* buffer, int32_t row, int32_t rowOffset) {
  return reinterpret_cast<const char*>(buffer) + (row - rowOffset) * sizeof(T);
}

template <typename T, typename Any>
void scatterDense(
    const Any* data,
    const int32_t* indices,
    int32_t size,
    T* target) {
  if constexpr (std::is_same_v<Any, char>) {
    for (auto i = 0; i < size; ++i) {
      target[indices[i]] = folly::loadUnaligned<T>(data + i * sizeof(T));
    }
    return;
  }

  auto source = reinterpret_cast<const T*>(data);
  if (source >= target && source < target + indices[size - 1]) {
    for (int32_t i = size - 1; i >= 0; --i) {
      target[indices[i]] = source[i];
    }
  } else {
    for (auto i = 0; i < size; ++i) {
      target[indices[i]] = source[i];
    }
  }
}

namespace detail {

template <typename T, typename A = xsimd::default_arch>
auto bitMaskIndices(uint8_t bits, const A& arch = {}) {
  return simd::loadGatherIndices<T>(simd::byteSetBits(bits), arch);
}

} // namespace detail

#if defined(__aarch64__) && !XSIMD_WITH_SVE
/// Evaluates 'filter' across four consecutive 128-bit NEON batches of dense
/// rows starting at 'firstRow', appending matching row numbers to 'filterHits'
/// and (when 'filterOnly' is false) matching values to 'rawValues'. Safe when
/// 'input' aliases 'rawValues + numValues'.
template <typename T, bool filterOnly, typename TFilter>
FOLLY_ALWAYS_INLINE void processFixedFilterDenseWideNeon(
    const T* input,
    int32_t firstRow,
    TFilter& filter,
    T* rawValues,
    int32_t* filterHits,
    int32_t& numValues) {
  static_assert(std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>);
  using Batch = xsimd::batch<T>;
  constexpr int32_t kWidth = Batch::size;
  const std::array<Batch, 4> batches{
      Batch::load_unaligned(input + 0 * kWidth),
      Batch::load_unaligned(input + 1 * kWidth),
      Batch::load_unaligned(input + 2 * kWidth),
      Batch::load_unaligned(input + 3 * kWidth),
  };
  const std::array<xsimd::batch_bool<T>, 4> masks{
      filter.testValues(batches[0]),
      filter.testValues(batches[1]),
      filter.testValues(batches[2]),
      filter.testValues(batches[3]),
  };

  if constexpr (std::is_same_v<T, int64_t>) {
    static constexpr uint8_t kBitWeights[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    static constexpr int32_t kLaneOffsets[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    const uint32x4_t lowPair = vuzp1q_u32(
        vreinterpretq_u32_u64(masks[0].data),
        vreinterpretq_u32_u64(masks[1].data));
    const uint32x4_t highPair = vuzp1q_u32(
        vreinterpretq_u32_u64(masks[2].data),
        vreinterpretq_u32_u64(masks[3].data));
    const uint16x8_t narrowed = vuzp1q_u16(
        vreinterpretq_u16_u32(lowPair), vreinterpretq_u16_u32(highPair));
    const uint8_t packedMask =
        vaddv_u8(vand_u8(vmovn_u16(narrowed), vld1_u8(kBitWeights)));
    if (!packedMask) {
      return;
    }
    const int32x4_t baseRow = vdupq_n_s32(firstRow);
    if (packedMask == 0xff) {
      vst1q_s32(
          filterHits + numValues, vaddq_s32(baseRow, vld1q_s32(kLaneOffsets)));
      vst1q_s32(
          filterHits + numValues + 4,
          vaddq_s32(baseRow, vld1q_s32(kLaneOffsets + 4)));
      if constexpr (!filterOnly) {
        batches[0].store_unaligned(rawValues + numValues + 0);
        batches[1].store_unaligned(rawValues + numValues + 2);
        batches[2].store_unaligned(rawValues + numValues + 4);
        batches[3].store_unaligned(rawValues + numValues + 6);
      }
      numValues += 8;
      return;
    }
    const int32_t* selectedLanes = simd::byteSetBits(packedMask);
    const int32_t numSelected = __builtin_popcount(packedMask);
    const int32x4_t lowIndices = vld1q_s32(selectedLanes);
    vst1q_s32(filterHits + numValues, vaddq_s32(lowIndices, baseRow));
    if (numSelected > 4) {
      const int32x4_t highIndices = vld1q_s32(selectedLanes + 4);
      vst1q_s32(filterHits + numValues + 4, vaddq_s32(highIndices, baseRow));
    }
    if constexpr (!filterOnly) {
      // Each selected int32 lane index in [0, 7] sits in byte 4 * k of
      // lowIndices/highIndices; scale by 8 and replicate across 8 bytes to
      // permute directly across all 64 input bytes via 4-register TBL.
      static constexpr uint8_t kReplicateEvenPair[16] = {
          0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4};
      static constexpr uint8_t kReplicateOddPair[16] = {
          8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12};
      static constexpr uint8_t kWithinLaneBytes[16] = {
          0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7};
      const uint8x16x4_t table = {{
          vreinterpretq_u8_s64(batches[0].data),
          vreinterpretq_u8_s64(batches[1].data),
          vreinterpretq_u8_s64(batches[2].data),
          vreinterpretq_u8_s64(batches[3].data),
      }};
      const uint8x16_t byteOffsets = vld1q_u8(kWithinLaneBytes);
      const uint8x16_t lowByteBases =
          vshlq_n_u8(vreinterpretq_u8_s32(lowIndices), 3);
      const uint8x16_t firstPermute = vaddq_u8(
          vqtbl1q_u8(lowByteBases, vld1q_u8(kReplicateEvenPair)), byteOffsets);
      vst1q_s64(
          rawValues + numValues,
          vreinterpretq_s64_u8(vqtbl4q_u8(table, firstPermute)));
      if (numSelected > 2) {
        const uint8x16_t secondPermute = vaddq_u8(
            vqtbl1q_u8(lowByteBases, vld1q_u8(kReplicateOddPair)), byteOffsets);
        vst1q_s64(
            rawValues + numValues + 2,
            vreinterpretq_s64_u8(vqtbl4q_u8(table, secondPermute)));
        if (numSelected > 4) {
          const int32x4_t highIndices = vld1q_s32(selectedLanes + 4);
          const uint8x16_t highByteBases =
              vshlq_n_u8(vreinterpretq_u8_s32(highIndices), 3);
          const uint8x16_t thirdPermute = vaddq_u8(
              vqtbl1q_u8(highByteBases, vld1q_u8(kReplicateEvenPair)),
              byteOffsets);
          vst1q_s64(
              rawValues + numValues + 4,
              vreinterpretq_s64_u8(vqtbl4q_u8(table, thirdPermute)));
          if (numSelected > 6) {
            const uint8x16_t fourthPermute = vaddq_u8(
                vqtbl1q_u8(highByteBases, vld1q_u8(kReplicateOddPair)),
                byteOffsets);
            vst1q_s64(
                rawValues + numValues + 6,
                vreinterpretq_s64_u8(vqtbl4q_u8(table, fourthPermute)));
          }
        }
      }
    }
    numValues += numSelected;
  } else {
    static constexpr uint8_t kBitWeights[16] = {
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    static constexpr int32_t kLaneOffsets[16] = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
    const uint16x8_t lowPair = vuzp1q_u16(
        vreinterpretq_u16_u32(masks[0].data),
        vreinterpretq_u16_u32(masks[1].data));
    const uint16x8_t highPair = vuzp1q_u16(
        vreinterpretq_u16_u32(masks[2].data),
        vreinterpretq_u16_u32(masks[3].data));
    const uint8x16_t weightedBytes = vandq_u8(
        vuzp1q_u8(
            vreinterpretq_u8_u16(lowPair), vreinterpretq_u8_u16(highPair)),
        vld1q_u8(kBitWeights));
    const uint8x8_t foldedBytes =
        vpadd_u8(vget_low_u8(weightedBytes), vget_high_u8(weightedBytes));
    const uint64_t combinedHalves = vget_lane_u64(
        vreinterpret_u64_u32(vpaddl_u16(vpaddl_u8(foldedBytes))), 0);
    const uint32_t packedMask = static_cast<uint32_t>(
        (combinedHalves | (combinedHalves >> 24)) & 0xffffu);
    if (!packedMask) {
      return;
    }
    const int32x4_t baseRow = vdupq_n_s32(firstRow);
    if (packedMask == 0xffffu) {
      for (int32_t group = 0; group < 4; ++group) {
        vst1q_s32(
            filterHits + numValues + group * 4,
            vaddq_s32(baseRow, vld1q_s32(kLaneOffsets + group * 4)));
      }
      if constexpr (!filterOnly) {
        for (int32_t group = 0; group < 4; ++group) {
          batches[group].store_unaligned(rawValues + numValues + group * 4);
        }
      }
      numValues += 16;
      return;
    }
    for (int32_t group = 0; group < 4; ++group) {
      const uint32_t nibbleMask = (packedMask >> (group * 4)) & 0xfu;
      if (!nibbleMask) {
        continue;
      }
      vst1q_s32(
          filterHits + numValues,
          vaddq_s32(
              vld1q_s32(simd::byteSetBits(nibbleMask)),
              vdupq_n_s32(firstRow + group * 4)));
      if constexpr (!filterOnly) {
        simd::filter(batches[group], static_cast<int>(nibbleMask))
            .store_unaligned(rawValues + numValues);
      }
      numValues += __builtin_popcount(nibbleMask);
    }
  }
}
#endif

// Filters and writes a SIMD register worth of values into scan
// output. T is the element type of 'values'. 'width' is the number
// of valid leading elements in 'values'.  Appends the row numbers
// of passing values to 'filterHits', starting at 'numValues'. If
// 'filterOnly' is false, also appends the passing values themselves
// into 'rawValues', starting at 'numValues'. Increments 'numValues'
// with the count of passing values. 'loadIndices' is a lambda that
// returns the row numbers corresponding to the elements in
// 'values'. These are not necessarily contiguous since values from
// non-contiguous rows may have been gathered for a single call to
// this. loadIndices is called with the zero-based index of the
// row-index SIMD batch corresponding to 'values'.
template <
    typename T,
    bool filterOnly,
    bool scatter,
    bool dense,
    typename TFilter,
    typename LoadIndices>
inline void processFixedFilter(
    xsimd::batch<T> values,
    int32_t width,
    int32_t firstRow,
    TFilter& filter,
    LoadIndices loadIndices,
    T* rawValues,
    int32_t* filterHits,
    int32_t& numValues) {
  constexpr int32_t kWidth = xsimd::batch<T>::size;
  constexpr int32_t kIndexLaneCount = xsimd::batch<int32_t>::size;
  constexpr bool kHasSecondIndexBatch = kWidth > kIndexLaneCount;
  static_assert(kWidth <= 2 * kIndexLaneCount);
  auto filterMask = simd::toBitMask(filter.testValues(values));
  if (!filterMask) {
    ; /* no values passed, no action*/
  } else if (filterMask == simd::allSetBitMask<T>()) {
    loadIndices(0).store_unaligned(filterHits + numValues);
    if (kHasSecondIndexBatch && width > kIndexLaneCount) {
      loadIndices(1).store_unaligned(filterHits + numValues + kIndexLaneCount);
    }
    if constexpr (!filterOnly) {
      values.store_unaligned(rawValues + numValues);
    }
    numValues += width;
  } else {
    auto validFilterMask = filterMask & bits::lowMask(width);
    auto indexBatchMask = kHasSecondIndexBatch
        ? validFilterMask & bits::lowMask(kIndexLaneCount)
        : validFilterMask;
    if constexpr (dense && !scatter) {
      (detail::bitMaskIndices<T>(indexBatchMask) + firstRow)
          .store_unaligned(filterHits + numValues);
    } else {
      simd::filter<int32_t>(
          loadIndices(0), indexBatchMask, xsimd::default_arch{})
          .store_unaligned(filterHits + numValues);
    }
    filterHits += __builtin_popcount(indexBatchMask);
    if constexpr (kHasSecondIndexBatch) {
      firstRow += kIndexLaneCount;
      indexBatchMask = validFilterMask >> kIndexLaneCount;
      if (indexBatchMask) {
        if constexpr (dense && !scatter) {
          (detail::bitMaskIndices<T>(indexBatchMask) + firstRow)
              .store_unaligned(filterHits + numValues);
        } else {
          simd::filter<int32_t>(
              loadIndices(1), indexBatchMask, xsimd::default_arch{})
              .store_unaligned(filterHits + numValues);
        }
      }
    }
    if constexpr (!filterOnly) {
      simd::filter(values, validFilterMask)
          .store_unaligned(rawValues + numValues);
    }
    numValues += __builtin_popcount(validFilterMask);
  }
}

struct NoHook;

template <
    typename T,
    bool filterOnly,
    bool scatter,
    typename TFilter,
    typename THook>
void fixedWidthScan(
    folly::Range<const int32_t*> rows,
    const int32_t* scatterRows,
    void* voidValues,
    int32_t* filterHits,
    int32_t& numValues,
    dwio::common::SeekableInputStream& input,
    const char*& bufferStart,
    const char*& bufferEnd,
    const TFilter& filter,
    THook& hook) {
  constexpr int32_t kWidth = xsimd::batch<T>::size;
  constexpr int32_t kIndexLaneCount = xsimd::batch<int32_t>::size;
  constexpr bool kHasSecondIndexBatch = kWidth > kIndexLaneCount;
  constexpr int32_t kStep = std::max(kWidth, kIndexLaneCount);
  static_assert(kStep % kWidth == 0);
  constexpr bool hasFilter =
      !std::is_same_v<TFilter, velox::common::AlwaysTrue>;
  constexpr bool hasHook = !std::is_same_v<THook, NoHook>;
  auto rawValues = reinterpret_cast<T*>(voidValues);
  loopOverBuffers<T>(
      rows,
      0,
      input,
      bufferStart,
      bufferEnd,
      [&](T value, int32_t rowIndex) {
        if (!hasFilter) {
          if (hasHook) {
            hook.addValueTyped(scatterRows[rowIndex], value);
          } else {
            auto targetRow = scatter ? scatterRows[rowIndex] : rowIndex;
            rawValues[targetRow] = value;
          }
          ++numValues;
        } else {
          if (velox::common::applyFilter(filter, value)) {
            auto targetRow = scatter ? scatterRows[rowIndex] : rows[rowIndex];
            filterHits[numValues++] = targetRow;
            if (!filterOnly) {
              rawValues[numValues - 1] = value;
            }
          }
        }
      },

      [&](const int32_t* rows,
          int32_t rowIndex,
          int32_t numRowsInBuffer,
          int32_t rowOffset,
          const T* buffer) {
        if constexpr (
            std::is_same_v<TFilter, velox::common::IsNotNull> && !hasHook) {
          // Nulls never reach this loop, so every value passes: copy the row
          // numbers and the values without testing them.
          const auto* hitRows = (scatter ? scatterRows : rows) + rowIndex;
          std::memcpy(
              filterHits + numValues,
              hitRows,
              sizeof(int32_t) * numRowsInBuffer);
          if constexpr (!filterOnly) {
            if (isDense(&rows[rowIndex], numRowsInBuffer)) {
              std::memcpy(
                  rawValues + numValues,
                  fixedWidthValueBytes<T>(buffer, rows[rowIndex], rowOffset),
                  sizeof(T) * numRowsInBuffer);
            } else {
              for (int32_t i = 0; i < numRowsInBuffer; ++i) {
                rawValues[numValues + i] =
                    folly::loadUnaligned<T>(fixedWidthValueBytes<T>(
                        buffer, rows[rowIndex + i], rowOffset));
              }
            }
          }
          numValues += numRowsInBuffer;
          return;
        }
        if constexpr (!hasFilter && !hasHook && !scatter) {
          if (isDense(&rows[rowIndex], numRowsInBuffer)) {
            std::memcpy(
                rawValues + numValues,
                fixedWidthValueBytes<T>(buffer, rows[rowIndex], rowOffset),
                sizeof(T) * numRowsInBuffer);
            numValues += numRowsInBuffer;
            return;
          }
        }
#if defined(__aarch64__) && !XSIMD_WITH_SVE
        if constexpr (
            hasFilter && !hasHook && !scatter &&
            (std::is_same_v<T, int32_t> || std::is_same_v<T, int64_t>)) {
          if (numRowsInBuffer >= 4 * kWidth &&
              isDense(&rows[rowIndex], numRowsInBuffer)) {
            const int32_t firstRow = rows[rowIndex];
            const T* sourceValues = buffer + firstRow - rowOffset;
            int32_t numProcessed{0};
            while (numProcessed + 4 * kWidth <= numRowsInBuffer) {
              processFixedFilterDenseWideNeon<T, filterOnly>(
                  sourceValues + numProcessed,
                  firstRow + numProcessed,
                  filter,
                  rawValues,
                  filterHits,
                  numValues);
              numProcessed += 4 * kWidth;
            }
            rowIndex += numProcessed;
            numRowsInBuffer -= numProcessed;
            if (numRowsInBuffer == 0) {
              return;
            }
          }
        }
#endif
        rowLoop<kStep>(
            rows,
            rowIndex,
            rowIndex + numRowsInBuffer,
            [&](int32_t rowIndex) {
              auto firstRow = rows[rowIndex];
              if (!hasFilter) {
                auto* firstValue =
                    fixedWidthValueBytes<T>(buffer, firstRow, rowOffset);
                if (hasHook) {
                  T values[kStep];
                  std::memcpy(values, firstValue, sizeof(T) * kStep);
                  hook.addValues(scatterRows + rowIndex, values, kStep);
                } else {
                  if (scatter) {
                    scatterDense(
                        firstValue, scatterRows + rowIndex, kStep, rawValues);
                  } else {
                    FOLLY_BUILTIN_MEMCPY(
                        rawValues + numValues, firstValue, sizeof(T) * kStep);
                  }
                }
                numValues += kStep;
              } else {
                for (auto step = 0; step < kStep / kWidth; ++step) {
                  auto values =
                      xsimd::load_unaligned(buffer + firstRow - rowOffset);
                  processFixedFilter<T, filterOnly, scatter, true>(
                      values,
                      kWidth,
                      firstRow,
                      filter,
                      [&](int32_t offset) {
                        return simd::loadGatherIndices<T>(
                            (scatter ? scatterRows : rows) + rowIndex +
                            kIndexLaneCount * offset);
                      },
                      rawValues,
                      filterHits,
                      numValues);
                  firstRow += kWidth;
                  rowIndex += kWidth;
                }
              }
            },
            [&](int32_t rowIndex) {
              for (auto step = 0; step < kStep / kWidth; ++step) {
                auto indices = simd::loadGatherIndices<T>(rows + rowIndex);
                xsimd::batch<T> values;
                if constexpr (kHasSecondIndexBatch) {
                  values =
                      simd::gather(buffer - rowOffset, rows + rowIndex, kWidth);
                } else {
                  values = simd::gather(buffer - rowOffset, indices);
                }
                if (!hasFilter) {
                  if (hasHook) {
#if defined(__GNUC__) && !defined(__clang__)
                    T values2[values.size];
                    values.store_unaligned(values2);
                    hook.addValues(scatterRows + rowIndex, values2, kWidth);
#else
                    hook.addValues(
                        scatterRows + rowIndex,
                        reinterpret_cast<T*>(&values),
                        kWidth);
#endif
                  } else {
                    if (scatter) {
                      scatterDense<T>(
                          &values, scatterRows + rowIndex, kWidth, rawValues);
                    } else {
                      values.store_unaligned(rawValues + numValues);
                    }
                    numValues += kWidth;
                  }
                } else {
                  processFixedFilter<T, filterOnly, scatter, false>(
                      values,
                      kWidth,
                      -1,
                      filter,
                      [&](int32_t offset) {
                        if (offset) {
                          return simd::loadGatherIndices<T>(
                              (scatter ? scatterRows : rows) + rowIndex +
                              kIndexLaneCount * offset);
                        }
                        return scatter
                            ? simd::loadGatherIndices<T>(scatterRows + rowIndex)
                            : indices;
                      },
                      rawValues,
                      filterHits,
                      numValues);
                }
                rowIndex += kWidth;
              }
            },
            [&](int32_t rowIndex, int32_t numRows) {
              int32_t step = 0;
              while (step < numRows) {
                xsimd::batch<T> values;
                int width = std::min<int32_t>(kWidth, numRows - step);
                if constexpr (kHasSecondIndexBatch) {
                  values =
                      simd::gather(buffer - rowOffset, rows + rowIndex, width);
                } else {
                  auto indices = simd::loadGatherIndices<T>(rows + rowIndex);
                  if (width < kWidth) {
                    values = simd::maskGather(
                        xsimd::broadcast<T>(0),
                        simd::leadingMask<T>(width),
                        buffer - rowOffset,
                        indices);
                  } else {
                    values = simd::gather(buffer - rowOffset, indices);
                  }
                }
                if (!hasFilter) {
                  if (hasHook) {
                    T values2[values.size];
                    values.store_unaligned(values2);
                    hook.addValues(scatterRows + rowIndex, values2, width);
                  } else {
                    if (scatter) {
                      scatterDense<T>(
                          &values, scatterRows + rowIndex, width, rawValues);
                    } else {
                      values.store_unaligned(rawValues + numValues);
                      numValues += width;
                    }
                  }
                } else {
                  processFixedFilter<T, filterOnly, scatter, false>(
                      values,
                      width,
                      -1,
                      filter,
                      [&](int32_t offset) {
                        return simd::loadGatherIndices<T>(
                            (scatter ? scatterRows : rows) + rowIndex +
                            kIndexLaneCount * offset);
                      },
                      rawValues,
                      filterHits,
                      numValues);
                }
                rowIndex += width;
                step += width;
              }
            });
      });
}

int32_t nonNullRowsFromDense(
    const uint64_t* nulls,
    int32_t numRows,
    raw_vector<int32_t>& nonNullRows);

// Translates between row numbers in terms of positions in a nullable
// column and row numbers in terms of actually stored non-null values.
//
// For each non-null row in 'rows', with null flags in 'nulls',
// innerRows gets the index into the non-null domain and outerRows is set to
// the corresponding row from 'rows'. If isFilter is true,
// 'outerRows[i] is rows[j], where j is the index of the 'ith'
// non-null in 'rows'. If isFilter is false, outerRows[i] is j, where
// j is the index of the 'ith' non-null in rows.  If outputNulls is
// true, 'resultNulls' has the ith bit set if rows[i] is null. The
// return value is true if outputNulls is true and 'rows'referenced at
// least one null row.
//
// If rows is {1, 3, 5} and rows 0 and 3 are null, and isFilter is
// false, innerRows is {0, 3} and outerRows is {0, 2}. Non-nulls get
// output so that we have gaps for rows that hit a null.  If
// 'isFilter' is true, then outerRows is {1, 5} because these are the
// non-null row numbers in the original 'rows'.. In other words, the
// filter case produces row numbers for the passing rows. A filter
// cannot pass for a null on this code path.
template <bool isFilter, bool outputNulls>
bool nonNullRowsFromSparse(
    const uint64_t* nulls,
    RowSet rows,
    raw_vector<int32_t>& innerRows,
    raw_vector<int32_t>& outerRows,
    uint8_t* resultNulls,
    int32_t& tailSkip);

template <bool isFilter, bool outputNulls>
bool nonNullRowsFromSparse(
    const uint64_t* nulls,
    RowSet rows,
    raw_vector<int32_t>& innerRows,
    raw_vector<int32_t>& outerRows,
    uint64_t* resultNulls,
    int32_t& tailSkip) {
  auto* resultNullBytes = reinterpret_cast<uint8_t*>(resultNulls);
  return nonNullRowsFromSparse<isFilter, outputNulls>(
      nulls, rows, innerRows, outerRows, resultNullBytes, tailSkip);
}

// See SelectiveColumnReader::useBulkPath.
template <typename Visitor, bool hasNulls>
bool useFastPath(Visitor& visitor) {
  return (!std::is_same_v<typename Visitor::DataType, int128_t>) &&
      process::hasSimd() && Visitor::FilterType::deterministic &&
      Visitor::kHasBulkPath &&
      (std::
           is_same_v<typename Visitor::FilterType, velox::common::AlwaysTrue> ||
       !hasNulls || !visitor.allowNulls()) &&
      (std::is_same_v<typename Visitor::HookType, NoHook> || !hasNulls ||
       Visitor::HookType::kSkipNulls);
}

template <typename Visitor>
bool useFastPath(Visitor& visitor, bool hasNulls) {
  return hasNulls ? useFastPath<Visitor, true>(visitor)
                  : useFastPath<Visitor, false>(visitor);
}

// Scatters 'numValues' elements of 'data' starting at data[sourceBegin] to
// indices given starting with target[targetBegin]. The scatter is done from
// last to first so as not to overwrite source data when copying from lower to
// higher indices. data[target[targetBegin + numValues - 1] = data[sourceBegin +
// numValues - 1] is the first copy in execution order and
// data[target[targetBegin]] = data[sourceBegin] is the last copy.
template <typename T>
void scatterNonNulls(
    int32_t targetBegin,
    int32_t numValues,
    int32_t sourceBegin,
    const int32_t* target,
    T* data);

// Processes a run of contiguous Ts in 'values'. 'values', starting at
// 'numValues' have been decoded from consecutive (dense case) or
// non-consecutive places in the encoding. The row number in the
// non-null space for values[numValues + i] is rows[rowIndex +i ].
// If hook, call it on
// all.  If no filter and no hook and no nulls, do nothing since the
// values are already in place. If no filter and nulls, scatter the
// values so that there is a gap for the nulls.
//
// If filter, filter the values and shift them down so that there are
// no gaps. Produce the passing row numbers in 'filterHits'. If there
// are nulls, scatter the passing row numbers.
//
// 'numInput' is the number of new values to process. The first of these is in
// values[numValues]. 'rowIndex' is the index of the corresponding value in
// 'scatterRows'
template <
    typename T,
    bool filterOnly,
    bool scatter,
    bool dense,
    typename TFilter,
    typename THook>
void processFixedWidthRun(
    folly::Range<const int32_t*> rows,
    int32_t rowIndex,
    int32_t numInput,
    const int32_t* scatterRows,
    T* values,
    int32_t* filterHits,
    int32_t& numValues,
    const TFilter& filter,
    THook& hook) {
  constexpr int32_t kWidth = xsimd::batch<T>::size;
  constexpr int32_t kIndexLaneCount = xsimd::batch<int32_t>::size;
  constexpr bool hasFilter =
      !std::is_same_v<TFilter, velox::common::AlwaysTrue>;
  constexpr bool hasHook = !std::is_same_v<THook, NoHook>;
  if (!hasFilter) {
    if (hasHook) {
      hook.addValues(scatterRows + rowIndex, values, rows.size());
    } else if (scatter) {
      scatterNonNulls(rowIndex, numInput, numValues, scatterRows, values);
      numValues = scatterRows[rowIndex + numInput - 1] + 1;
    } else {
      // The values are already in place.
      numValues += numInput;
    }
    return;
  }
  auto end = numInput & ~(kWidth - 1);
  int32_t row = 0;
  int32_t valuesBegin = numValues;
  // Process full vectors
  for (; row < end; row += kWidth) {
    auto valueVector = xsimd::load_unaligned(values + valuesBegin + row);
    processFixedFilter<T, filterOnly, scatter, dense>(
        valueVector,
        kWidth,
        rows[rowIndex + row],
        filter,
        [&](int32_t offset) {
          return simd::loadGatherIndices<T>(
              (scatter ? scatterRows : rows.data()) + rowIndex + row +
              offset * kIndexLaneCount);
        },
        values,
        filterHits,
        numValues);
  }
  if (numInput > end) {
    auto valueVector = xsimd::load_unaligned(values + valuesBegin + row);
    processFixedFilter<T, filterOnly, scatter, dense>(
        valueVector,
        numInput - end,
        rows[rowIndex + row],
        filter,
        [&](int32_t offset) {
          return simd::loadGatherIndices<T>(
              (scatter ? scatterRows : rows.data()) + row + rowIndex +
              offset * kIndexLaneCount);
        },
        values,
        filterHits,
        numValues);
  }
}

} // namespace facebook::velox::dwio::common
