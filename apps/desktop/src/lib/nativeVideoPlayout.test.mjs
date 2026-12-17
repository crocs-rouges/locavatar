import test from "node:test";
import assert from "node:assert/strict";
import { decodeNativeFrame, NativeVideoPlayout } from "./nativeVideoPlayout.ts";

test("a half-second burst is shown one frame at a time from the audio clock", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  for (let i = 0; i < 12; i++) {
    const at = 0.020 + i / 24;
    playout.pushSpeech(i, 1, at, at + 1 / 24);
  }
  playout.endSpeech();
  const presented = [];
  for (let tick = 0; tick < 33; tick++) {
    const frame = playout.takeFrame(tick / 60);
    if (frame !== undefined) presented.push(frame);
  }
  assert.deepEqual(presented, [...Array(12).keys()]);
});

test("refresh lag presents only the latest due video frame, never a future one", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  for (let i = 0; i < 5; i++) playout.pushSpeech(i, 1, i / 24, (i + 1) / 24);
  assert.equal(playout.takeFrame(0.09), 2);
  assert.equal(playout.takeFrame(0.10), undefined);
  assert.equal(playout.takeFrame(0.125), 3);
});

test("the latest idle frame cannot overwrite queued speech or its audio tail", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  playout.pushSpeech("speech 1", 1, 1, 1 + 1 / 24);
  playout.pushSpeech("speech 2", 1, 1 + 1 / 24, 1 + 2 / 24);
  playout.endSpeech();
  playout.pushIdle("idle 1");
  playout.pushIdle("idle newest");
  assert.equal(playout.takeFrame(1), "speech 1");
  assert.equal(playout.takeFrame(1.05), "speech 2");
  assert.equal(playout.takeFrame(1.08), undefined);
  assert.equal(playout.needsRefresh, true);
  assert.equal(playout.takeFrame(1.09), "idle newest");
  assert.equal(playout.needsRefresh, false);
});

test("starting another reply does not erase the current speech tail", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  playout.pushSpeech("first", 1, 1, 1.01);
  playout.endSpeech();
  playout.pushIdle("old idle");
  playout.beginSpeech();
  playout.pushSpeech("second", 1, 1.02, 1.03);
  assert.equal(playout.takeFrame(1), "first");
  assert.equal(playout.takeFrame(1.015), undefined);
  assert.equal(playout.takeFrame(1.02), "second");
  playout.endSpeech();
  assert.equal(playout.takeFrame(1.04), undefined);
});

test("bounded buffering retains early ordered frames under memory pressure", () => {
  const playout = new NativeVideoPlayout(10, 2);
  playout.beginSpeech();
  assert.equal(playout.pushSpeech("first", 4, 1, 1.01), true);
  assert.equal(playout.pushSpeech("exceeds byte budget", 7, 1.01, 1.02), false);
  assert.equal(playout.pushSpeech("second", 6, 1.02, 1.03), true);
  assert.equal(playout.pushSpeech("exceeds packet budget", 1, 1.03, 1.04), false);
  assert.equal(playout.takeFrame(1.025), "second");
  assert.equal(playout.pushSpeech("memory reusable", 10, 1.04, 1.05), true);
  assert.equal(playout.takeFrame(1.04), "memory reusable");
});

test("reset discards all prior generation frames and deadlines", () => {
  const playout = new NativeVideoPlayout();
  playout.beginSpeech();
  playout.pushSpeech("old speech", 1, 100, 101);
  playout.endSpeech();
  playout.pushIdle("old idle");
  playout.reset();
  assert.equal(playout.speaking, false);
  assert.equal(playout.needsRefresh, false);
  assert.equal(playout.takeFrame(1000), undefined);
  playout.pushIdle("new idle");
  assert.equal(playout.takeFrame(0), "new idle");
});

test("invalid packet length, dimensions, or PCM alignment is rejected", () => {
  const buffer = new ArrayBuffer(24), v = new DataView(buffer);
  v.setUint8(0, 1);
  v.setUint32(1, 1, true);
  v.setUint32(5, 1, true);
  v.setUint32(9, 3, true);
  v.setUint32(13, 4, true);
  v.setUint8(17, 42);
  v.setInt16(20, 2048, true);
  assert.equal(decodeNativeFrame(buffer)?.rgb[0], 42);
  assert.equal(decodeNativeFrame(buffer)?.pcm.getInt16(0, true), 2048);
  assert.equal(decodeNativeFrame(buffer.slice(0, -1)), null);
  v.setUint32(1, 0xFFFFFFFF, true);
  assert.equal(decodeNativeFrame(buffer), null);
  v.setUint32(1, 1, true);
  v.setUint32(13, 3, true);
  assert.equal(decodeNativeFrame(buffer), null);
});
