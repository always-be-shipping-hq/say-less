const { test } = require("node:test");
const assert = require("node:assert/strict");
const { readFileSync } = require("node:fs");
const vm = require("node:vm");
// Load the actual classic script that Studio embeds, not a copy of its logic.
const context = vm.createContext({});
vm.runInContext(readFileSync(require.resolve("../bridge/ui/screen-review.js"), "utf8"), context);
const a = "fixture/one.png", b = "fixture/two.png";
test("nothing inferred before consent; blank review leaves the selection alone", () => {
  const r = context.createScreenReview();
  assert.equal(r.folder(a), "");
  assert.equal(r.confirm([a], " "), false);
  assert.equal(r.folder(a), "");
});
test("confirm groups just the selected screenshots; correction replaces a suggestion", () => {
  const r = context.createScreenReview();
  assert.equal(r.confirm([], "Example"), false);
  r.confirm([a], "Example");
  assert.equal(r.folder(a), "People/Example");
  assert.equal(r.folder(b), "");
  r.confirm([a, b], "Another");
  assert.equal(r.folder(a), r.folder(b));
  assert.equal(r.folder(a), "People/Another");
});
test("skip clears only the selection and a new view starts empty", () => {
  const r = context.createScreenReview();
  r.confirm([a, b], "Example"); r.skip([a]);
  assert.equal(r.folder(a), "");
  assert.equal(r.folder(b), "People/Example");
  assert.equal(context.createScreenReview().folder(b), "");
});
test("an identity is a label, never a path or markup", () => {
  const r = context.createScreenReview();
  for (const value of ["../escape", "a/b", "a\\b", "<input>", "x\ny"])
    assert.throws(() => r.confirm([a], value), /short name/);
  assert.equal(r.folder(a), "");
});
