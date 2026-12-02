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
#include "velox/core/PlanFragment.h"
#include "velox/exec/Task.h"
#include "velox/vector/tests/utils/VectorTestBase.h"

#include <gtest/gtest.h>
#include <map>

namespace facebook::velox::exec::test {
class HashBuildBatchStoreTest : public testing::Test,
                                public velox::test::VectorTestBase {
 protected:
  static void SetUpTestSuite() {
    memory::MemoryManager::testingSetInstance(memory::MemoryManager::Options{});
  }

  struct Result {
    std::map<std::string, int> rows;
    uint64_t batchStoredRows{0};
    uint64_t scalarStoredRows{0};
  };

  core::HashJoinNodePtr join(
      VectorPtr probe,
      const std::vector<VectorPtr>& builds,
      core::JoinType type,
      bool nullAware = false,
      bool nullAsValue = false) {
    auto left = std::make_shared<core::ValuesNode>(
        "probe", std::vector<RowVectorPtr>{makeRowVector({"k"}, {probe})});
    std::vector<RowVectorPtr> inputs;
    for (auto& build : builds) {
      inputs.push_back(makeRowVector({"bk"}, {build}));
    }
    auto right = std::make_shared<core::ValuesNode>("build", inputs);
    return std::make_shared<core::HashJoinNode>(
        "join",
        type,
        nullAware,
        std::vector<core::FieldAccessTypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(probe->type(), "k")},
        std::vector<core::FieldAccessTypedExprPtr>{
            std::make_shared<core::FieldAccessTypedExpr>(probe->type(), "bk")},
        nullptr,
        left,
        right,
        left->outputType(),
        false,
        nullAsValue);
  }

  Result run(const core::HashJoinNodePtr& plan, bool batchStore) {
    auto context = core::QueryCtx::create(
        nullptr,
        core::QueryConfig({
            {core::QueryConfig::kHashBuildBatchStoreEnabled,
             batchStore ? "true" : "false"},
            {core::QueryConfig::kAbandonDedupHashMapMinPct, "0"},
            {core::QueryConfig::kPreferredOutputBatchRows, "17"},
        }));
    auto task = Task::create(
        "batch-store-test",
        core::PlanFragment(plan),
        0,
        context,
        Task::ExecutionMode::kSerial);
    Result result;
    while (auto output = task->next()) {
      auto materialized =
          BaseVector::create(output->type(), output->size(), pool());
      materialized->copy(output.get(), 0, 0, output->size());
      for (auto row = 0; row < output->size(); ++row) {
        ++result.rows[materialized->toString(row)];
      }
    }
    EXPECT_TRUE(task->isFinished());
    for (auto& pipeline : task->taskStats().pipelineStats) {
      for (auto& op : pipeline.operatorStats) {
        if (auto it = op.runtimeStats.find("hashBuildBatchStoredRows");
            it != op.runtimeStats.end()) {
          result.batchStoredRows += it->second.sum;
        }
        if (auto it = op.runtimeStats.find("hashBuildScalarStoredRows");
            it != op.runtimeStats.end()) {
          result.scalarStoredRows += it->second.sum;
        }
      }
    }
    return result;
  }
};

TEST_F(HashBuildBatchStoreTest, batchStoreDenseSparseAndSmallInputs) {
  auto probe = makeFlatVector<int64_t>(257, [](auto row) { return row * 2; });
  auto dense = makeFlatVector<int64_t>(129, [](auto row) { return row; });
  auto sparse = makeFlatVector<int64_t>(
      129,
      [](auto row) { return row; },
      velox::test::VectorMaker::nullEvery(13));
  auto small = makeFlatVector<int64_t>({1, 2, 3});
  for (auto type : {core::JoinType::kLeftSemiFilter, core::JoinType::kAnti}) {
    for (auto input : {dense, sparse, small}) {
      auto plan = join(probe, {input, input}, type);
      auto batched = run(plan, true);
      EXPECT_EQ(batched.rows, run(plan, false).rows);
      if (input == dense) {
        EXPECT_EQ(batched.batchStoredRows, 258);
        EXPECT_EQ(batched.scalarStoredRows, 0);
      } else {
        EXPECT_EQ(batched.batchStoredRows, 0);
        EXPECT_GT(batched.scalarStoredRows, 0);
      }
    }
  }
}

TEST_F(HashBuildBatchStoreTest, batchStoreNullableOuterKeys) {
  auto probe = makeFlatVector<int64_t>(257, [](auto row) { return row * 2; });
  auto build = makeFlatVector<int64_t>(
      129,
      [](auto row) { return row; },
      velox::test::VectorMaker::nullEvery(13));
  for (auto type : {core::JoinType::kFull, core::JoinType::kRight}) {
    auto plan = join(probe, {build, build}, type);
    auto batched = run(plan, true);
    EXPECT_EQ(batched.rows, run(plan, false).rows);
    EXPECT_EQ(batched.batchStoredRows, 258);
  }
}
} // namespace facebook::velox::exec::test
