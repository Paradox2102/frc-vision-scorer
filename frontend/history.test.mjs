import test from "node:test";
import assert from "node:assert/strict";
import { eligibleTiming, reviewUrl } from "./src/model.ts";

test("the selected replay survives history links", () => {
  assert.equal(
    reviewUrl("2026cur_qm1", "full"),
    "/?match=2026cur_qm1&replay=full",
  );
  assert.equal(reviewUrl("2026cur_qm1"), "/?match=2026cur_qm1");
});

test("rental averages exclude cleanup, incomplete and late runs", () => {
  const job = { rental_start: 50, released: 150, minutes: 60 };
  assert.equal(eligibleTiming(job), true);
  for (const override of [
    { reuse_gpu: true },
    { key_pending: true },
    { cleanup_failed: true },
    { failed_at: "Import" },
    { released: 40 },
    { released: 8120 },
    { deadline: 140 },
    { released: undefined },
  ]) {
    assert.equal(eligibleTiming({ ...job, ...override }), false);
  }
});
